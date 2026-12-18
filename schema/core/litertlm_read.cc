// Copyright 2025 The ODML Authors.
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

#include "schema/core/litertlm_read.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>  // NOLINT
#include <fstream>
#include <functional>
#include <iosfwd>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "flatbuffers/base.h"  // from @flatbuffers
#include "flatbuffers/verifier.h"  // from @flatbuffers
#include "runtime/util/memory_mapped_file.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/status_macros.h"  // NOLINT
#include "schema/core/litertlm_header.h"
#include "flatbuffers/verifier.h"  // from @flatbuffers
#include "schema/core/litertlm_header_schema_generated.h"
#include "schema/core/litertlm_utils.h"
#include "zconf.h"  // from @zlib
#include "zlib.h"  // from @zlib
#include "sentencepiece_processor.h"  // from @sentencepiece
#include "tflite/model_builder.h"  // from @litert
#include "tflite/stderr_reporter.h"  // from @litert

namespace litert {
namespace lm {
namespace schema {

using litert::lm::proto::LlmMetadata;

bool IsLiteRTLMFile(absl::string_view content) {
  if (content.size() < 8) {
    return false;
  }

  return content.substr(0, 8) == "LITERTLM";
}

bool IsLiteRTLMFile(std::istream& stream) {
  char magic_number[8];
  stream.read(magic_number, 8);
  if (stream.gcount() != 8 || std::string(magic_number, 8) != "LITERTLM") {
    return false;
  }
  return true;
}

LitertlmHeader::LitertlmHeader(std::unique_ptr<uint8_t[]> buffer_) {
  reset(std::move(buffer_));
}

LitertlmHeader::LitertlmHeader(LitertlmHeader&& other) noexcept
    : buffer(std::move(other.buffer)),
      metadata(std::exchange(other.metadata, nullptr)),
      major_version(std::exchange(other.major_version, 0)),
      minor_version(std::exchange(other.minor_version, 0)),
      patch_version(std::exchange(other.patch_version, 0)),
      header_end_offset(std::exchange(other.header_end_offset, 0)) {}

LitertlmHeader& LitertlmHeader::operator=(LitertlmHeader&& other) noexcept {
  if (this != &other) {
    buffer = std::move(other.buffer);
    metadata = std::exchange(other.metadata, nullptr);
    major_version = std::exchange(other.major_version, 0);
    minor_version = std::exchange(other.minor_version, 0);
    patch_version = std::exchange(other.patch_version, 0);
    header_end_offset = std::exchange(other.header_end_offset, 0);
  }
  return *this;
}

void LitertlmHeader::reset(std::unique_ptr<uint8_t[]> buffer_) {
  buffer = std::move(buffer_);
  if (buffer) {
    metadata = GetLiteRTLMMetaData(buffer.get());
  } else {
    metadata = nullptr;
  }
}

namespace {

// Returns the error for a read from `stream` that failed. A file that is being
// verified and ends early is invalid input. Every other failure is an internal
// error, as it always is for a file that is not verified.
absl::Status ReadError(const std::istream& stream,
                       const ReadHeaderOptions& options,
                       absl::string_view message) {
  if (options.verify && stream.eof()) {
    return absl::InvalidArgumentError(message);
  }
  return absl::InternalError(message);
}

// Checks that the sections in `metadata` are non-overlapping ranges after the
// header (which ends at `header_end_offset`), and inside the file if
// `file_size` is known. `metadata` must be verified and have section metadata.
absl::Status VerifySectionRanges(const LiteRTLMMetaData& metadata,
                                 uint64_t header_end_offset,
                                 std::optional<uint64_t> file_size) {
  // `objects` is a required field, so the verifier already checked that it is
  // present.
  const auto& sections = *metadata.section_metadata()->objects();
  struct SectionBounds {
    flatbuffers::uoffset_t index;
    uint64_t begin_offset;
    uint64_t end_offset;
  };
  std::vector<SectionBounds> ordered_sections;
  ordered_sections.reserve(sections.size());
  for (flatbuffers::uoffset_t i = 0; i < sections.size(); ++i) {
    const SectionObject* section = sections.Get(i);
    if (section->begin_offset() > section->end_offset() ||
        section->begin_offset() < header_end_offset ||
        (file_size.has_value() && section->end_offset() > *file_size)) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Invalid LiteRT-LM header: section %d covers [%d, %d), which is not "
          "a range after the header (ending at %d)%s.",
          i, section->begin_offset(), section->end_offset(), header_end_offset,
          file_size.has_value()
              ? absl::StrFormat(" and inside the file (%d bytes)", *file_size)
              : ""));
    }
    ordered_sections.push_back(
        {i, section->begin_offset(), section->end_offset()});
  }
  // Break ties by end offset so that an empty section [x, x) next to [x, y) is
  // accepted regardless of their order in the header.
  std::sort(ordered_sections.begin(), ordered_sections.end(),
            [](const SectionBounds& a, const SectionBounds& b) {
              return std::tie(a.begin_offset, a.end_offset, a.index) <
                     std::tie(b.begin_offset, b.end_offset, b.index);
            });
  for (size_t i = 1; i < ordered_sections.size(); ++i) {
    const SectionBounds& prev = ordered_sections[i - 1];
    const SectionBounds& curr = ordered_sections[i];
    if (curr.begin_offset < prev.end_offset) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Invalid LiteRT-LM header: section %d [%d, %d) overlaps section %d "
          "[%d, %d).",
          curr.index, curr.begin_offset, curr.end_offset, prev.index,
          prev.begin_offset, prev.end_offset));
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status ReadHeaderFromLiteRTLM(std::istream& litertlm_stream,
                                    LitertlmHeader* header,
                                    const ReadHeaderOptions& options) {
  // 0. Read magic number and version.
  char magic_number[8];
  litertlm_stream.read(magic_number, 8);
  if (litertlm_stream.gcount() != 8 ||
      std::string(magic_number, 8) != "LITERTLM") {
    return absl::InvalidArgumentError(
        absl::StrFormat("Invalid magic number or failed to read: %s",
                        std::string(magic_number, litertlm_stream.gcount())));
  }

  litertlm_stream.read(reinterpret_cast<char*>(&header->major_version),
                       sizeof(uint32_t));
  litertlm_stream.read(reinterpret_cast<char*>(&header->minor_version),
                       sizeof(uint32_t));
  litertlm_stream.read(reinterpret_cast<char*>(&header->patch_version),
                       sizeof(uint32_t));

  if (!litertlm_stream) {
    return ReadError(litertlm_stream, options, "Failed to read version bytes.");
  }

  // If major version doesn't match our current major version,
  // bail out for now
  if (header->major_version != LITERTLM_MAJOR_VERSION) {
    return absl::UnimplementedError(
        absl::StrFormat("Unimplemented Error: This reader doesn't support "
                        "version %d, expected version %d.",
                        header->major_version, LITERTLM_MAJOR_VERSION));
  }

  // 1. Skip 4 bytes of padding.
  litertlm_stream.ignore(4);
  if (!litertlm_stream) {
    return ReadError(litertlm_stream, options,
                     "Failed to skip padding after version.");
  }

  // 2. Read the header end offset.
  uint64_t header_end_offset;
  litertlm_stream.read(reinterpret_cast<char*>(&header_end_offset),
                       sizeof(uint64_t));
  if (!litertlm_stream) {
    return ReadError(litertlm_stream, options,
                     "Failed to read header end offset.");
  }

  // Calculate the header size.
  std::streampos current_position = litertlm_stream.tellg();
  if (current_position == -1) {
    return absl::InternalError("Failed to get current stream position.");
  }
  // Ensure header_end_offset is greater than or equal to current_position
  if (header_end_offset < static_cast<uint64_t>(current_position)) {
    return absl::InvalidArgumentError(
        "Invalid header end offset: smaller than current position.");
  }
  if (options.verify) {
    // The loaders read no more than the first block to find the header, and
    // the bound keeps the allocation below small whatever the file claims.
    if (header_end_offset > kLitertlmBlockSizeBytes) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Invalid LiteRT-LM header: it ends at offset %d, but a header must "
          "end within the first %d bytes of the file.",
          header_end_offset, kLitertlmBlockSizeBytes));
    }
    if (options.file_size.has_value() &&
        header_end_offset > *options.file_size) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Invalid LiteRT-LM header: it ends at offset %d, which is past the "
          "end of the file (%d bytes).",
          header_end_offset, *options.file_size));
    }
  }
  uint64_t header_size =
      header_end_offset - static_cast<uint64_t>(current_position);
  // The header size comes from the file, so bound it before any memory is
  // allocated for it. The headers that the builders write are a few KiB.
  // flatbuffers::Verifier also requires a buffer smaller than
  // FLATBUFFERS_MAX_BUFFER_SIZE, the largest size that a FlatBuffer can have.
  constexpr uint64_t kMaxHeaderSize = uint64_t{64} * 1024 * 1024;
  static_assert(kMaxHeaderSize < FLATBUFFERS_MAX_BUFFER_SIZE);
  if (header_size > kMaxHeaderSize) {
    return absl::InvalidArgumentError(
        "Invalid header end offset: the header is too large.");
  }

  // 3. Read the header data in chunks, so that a file that is shorter than the
  // header it declares fails before memory for the declared size is allocated.
  constexpr uint64_t kReadChunkSize = 64 * 1024;
  std::vector<uint8_t> header_bytes;
  while (header_bytes.size() < header_size) {
    const size_t read_size = static_cast<size_t>(
        std::min(header_size - header_bytes.size(), kReadChunkSize));
    const size_t read_offset = header_bytes.size();
    header_bytes.resize(read_offset + read_size);
    litertlm_stream.read(
        reinterpret_cast<char*>(header_bytes.data() + read_offset), read_size);
    if (!litertlm_stream) {
      return ReadError(litertlm_stream, options, "Failed to read header data.");
    }
  }
  // Memory from `new[]` is aligned for every scalar type, which the flatbuffer
  // verifier requires.
  auto header_buffer = std::make_unique<uint8_t[]>(header_size);
  absl::c_copy(header_bytes, header_buffer.get());

  // 4. Verify the header. Its bytes come from the file, so no accessor may
  // follow an offset in them before the verifier has checked that the offset
  // stays inside the buffer.
  flatbuffers::Verifier verifier(header_buffer.get(), header_size,
                                 flatbuffers::Verifier::Options{});
  if (!VerifyLiteRTLMMetaDataBuffer(verifier)) {
    return absl::InvalidArgumentError(
        "Invalid LiteRT-LM header: the metadata FlatBuffer is corrupt.");
  }
  // The schema does not require `section_metadata`, so the verifier accepts a
  // header without it, but the readers of the header dereference it.
  const LiteRTLMMetaData* metadata = GetLiteRTLMMetaData(header_buffer.get());
  if (metadata->section_metadata() == nullptr) {
    return absl::InvalidArgumentError(
        "Invalid LiteRT-LM header: the section metadata is missing.");
  }
  if (options.verify) {
    ABSL_RETURN_IF_ERROR(VerifySectionRanges(*metadata, header_end_offset,
                                             options.file_size));
  }

  // Verify FlatBuffer integrity before interpreting the header.
  // Without this, a crafted .litertlm file with malicious internal offsets
  // can cause out-of-bounds heap reads when metadata fields are accessed.
  flatbuffers::Verifier verifier(header_buffer.get(), header_size);
  if (!VerifyLiteRTLMMetaDataBuffer(verifier)) {
    return absl::InvalidArgumentError(
        "LiteRTLM header contains invalid FlatBuffer metadata.");
  }

  header->reset(std::move(header_buffer));
  header->header_end_offset = header_end_offset;
  return absl::OkStatus();
}

// The public function that takes a file path.
absl::Status ReadHeaderFromLiteRTLM(const std::string& litertlm_path,
                                    LitertlmHeader* header,
                                    const ReadHeaderOptions& options) {
  std::ifstream input_file_stream(litertlm_path, std::ios::binary);
  if (!input_file_stream.is_open()) {
    return absl::InternalError(
        absl::StrFormat("Could not open file: %s", litertlm_path));
  }

  ReadHeaderOptions stream_options = options;
  if (options.verify && !options.file_size.has_value()) {
    // Verify the sections against the size that the file has now.
    input_file_stream.seekg(0, std::ios::end);
    const std::streamoff file_size = input_file_stream.tellg();
    input_file_stream.seekg(0, std::ios::beg);
    if (!input_file_stream || file_size < 0) {
      return absl::InternalError(
          absl::StrFormat("Could not get the size of file: %s", litertlm_path));
    }
    stream_options.file_size = static_cast<uint64_t>(file_size);
  }

  absl::Status status =
      ReadHeaderFromLiteRTLM(input_file_stream, header, stream_options);

  return status;
}

// The public function that takes a pointer and a length.
absl::Status ReadHeaderFromLiteRTLM(const void* data, std::size_t length,
                                    LitertlmHeader* header,
                                    const ReadHeaderOptions& options) {
  // The stream buffer takes a pointer to non-const, but it only reads.
  char* char_data = const_cast<char*>(static_cast<const char*>(data));
  // Create a streambuf instance based on the given buffer info.
  MemoryStreamBuf sbuf(char_data, length);
  // Create an istream using the custom streambuf.
  std::istream input_stream(&sbuf);

  absl::Status status = ReadHeaderFromLiteRTLM(input_stream, header, options);
  // Cleanup of the streambuf and istream is automatic upon exit.
  return status;
}

template <AnySectionDataType SectionT, typename T, typename... Args>
absl::Status ReadValueTFromSection(
    const std::string& litertlm_path, int section_idx, T* data,
    std::function<absl::Status(const std::string&, uint64_t, uint64_t, T*,
                               Args...)>
        read_section_into_t,
    Args&&... additional_args) {
  LitertlmHeader header;

  // Read the header information.
  ABSL_RETURN_IF_ERROR(
      ReadHeaderFromLiteRTLM(litertlm_path, &header));  // NOLINT

  auto sections = header.metadata->section_metadata()->objects();
  // Check if the section_idx is valid.
  if (section_idx < 0 || section_idx >= sections->size()) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Invalid section index: %d, num sections = %d",
                        section_idx, sections->size()));
  }

  const SectionObject* section = sections->Get(section_idx);

  // Verify that the section type is correct.
  if (section->data_type() != SectionT) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Section %d is not the expected type.  It is: %s, expected %d",
        section_idx, AnySectionDataTypeToString(section->data_type()),
        static_cast<int>(SectionT)));
  }

  // Calculate the size of the data.
  size_t end_offset = section->end_offset();
  size_t begin_offset = section->begin_offset();
  if (begin_offset > end_offset) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Section %d has invalid offsets: begin_offset (%d) > end_offset (%d).",
        section_idx, begin_offset, end_offset));
  }
  size_t data_size = end_offset - begin_offset;
  if (data_size == 0) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Section %d has zero size.", section_idx));
  }

  return read_section_into_t(litertlm_path, begin_offset, end_offset, data,
                             std::forward<Args>(additional_args)...);
}

// Function to read TFLite model data from a section.
absl::Status ReadSectionIntoTFLite(
    const std::string& litertlm_path, uint64_t begin_offset,
    uint64_t end_offset,
    std::unique_ptr<tflite::FlatBufferModel>* tflite_model) {
  size_t model_size = end_offset - begin_offset;

  // Create the MMappedAllocation
  std::unique_ptr<tflite::Allocation> mmap_alloc =
      std::make_unique<tflite::MMAPAllocation>(litertlm_path.c_str(),
                                               begin_offset, model_size,
                                               tflite::DefaultErrorReporter());

  // Move the allocation into the FlatBufferModel and build the TFLite
  *tflite_model =
      tflite::FlatBufferModel::BuildFromAllocation(std::move(mmap_alloc));
  return absl::OkStatus();
}

// Function to read TFLite model data from a section.
absl::Status ReadSectionIntoTFLiteMappedFile(
    const std::string& litertlm_path, uint64_t begin_offset,
    uint64_t end_offset, std::unique_ptr<tflite::FlatBufferModel>* tflite_model,
    std::unique_ptr<MemoryMappedFile>* mapped_file) {
  size_t model_size = end_offset - begin_offset;

  // Create the scoped file
  auto model_file = lm::ScopedFile::Open(litertlm_path);

  litert::lm::ScopedFile::PlatformFile platform_file =
      model_file.value().file();

  absl::StatusOr<std::unique_ptr<MemoryMappedFile>> mmap_status =
      litert::lm::MemoryMappedFile::Create(platform_file, begin_offset,
                                           model_size, "section");
  if (!mmap_status.ok()) {
    ABSL_LOG(ERROR) << "Failed to create memory-mapped file: "
                    << mmap_status.status();
    return absl::InternalError("Failed to create memory-mapped file");
  }

  *mapped_file = std::move(*mmap_status);
  *tflite_model = tflite::FlatBufferModel::BuildFromBuffer(
      reinterpret_cast<const char*>((*mapped_file)->data()),
      (*mapped_file)->length());
  return absl::OkStatus();
}

// Function to read LlmMetadata from a section.
absl::Status ReadSectionIntoLlmMetadata(const std::string& litertlm_path,
                                        uint64_t begin_offset,
                                        uint64_t end_offset,
                                        LlmMetadata* llm_metadata) {
  // Create an ifstream from the file.
  std::ifstream input_file_stream(litertlm_path, std::ios::binary);
  if (!input_file_stream.is_open()) {
    return absl::InternalError(
        absl::StrFormat("Could not open file: %s", litertlm_path));
  }
  input_file_stream.seekg(begin_offset);

  size_t size = end_offset - begin_offset;
  std::unique_ptr<char[]> buffer(new char[size]);
  input_file_stream.read(buffer.get(), size);
  if (!input_file_stream) {
    return absl::InternalError(
        absl::StrFormat("Could not read %d bytes from stream.", size));
  }
  llm_metadata->ParseFromString(absl::string_view(buffer.get(), size));
  return absl::OkStatus();
}

// Function to read a SP Tokenizer from a section.
absl::Status ReadSectionIntoSPTokenizer(
    const std::string& litertlm_path, uint64_t begin_offset,
    uint64_t end_offset, sentencepiece::SentencePieceProcessor* sp_proc) {
  // Create an ifstream from the file.
  std::ifstream input_file_stream(litertlm_path, std::ios::binary);
  if (!input_file_stream.is_open()) {
    return absl::InternalError(
        absl::StrFormat("Could not open file: %s", litertlm_path));
  }
  input_file_stream.seekg(begin_offset);

  size_t size = end_offset - begin_offset;
  std::unique_ptr<char[]> buffer(new char[size]);
  input_file_stream.read(buffer.get(), size);
  if (!input_file_stream) {
    return absl::InternalError(
        absl::StrFormat("Could not read %d bytes from stream.", size));
  }
  absl::string_view buffer_view(buffer.get(), size);
  return sp_proc->LoadFromSerializedProto(buffer_view);
}

absl::Status ReadSectionIntoBinaryData(const std::string& litertlm_path,
                                       uint64_t begin_offset,
                                       uint64_t end_offset,
                                       std::vector<uint8_t>* data) {
  // Create an ifstream from the file.
  std::ifstream input_file_stream(litertlm_path, std::ios::binary);
  if (!input_file_stream.is_open()) {
    return absl::InternalError(
        absl::StrFormat("Could not open file: %s", litertlm_path));
  }
  input_file_stream.seekg(begin_offset);

  size_t size = end_offset - begin_offset;
  data->resize(size);
  input_file_stream.read(reinterpret_cast<char*>(data->data()), size);
  if (!input_file_stream) {
    return absl::InternalError(
        absl::StrFormat("Could not read %d bytes from stream.", size));
  }
  return absl::OkStatus();
}

absl::Status DecompressData(const uint8_t* compressed_data,
                            size_t compressed_data_length,
                            std::vector<uint8_t>* output) {
  // The first uint64_t bytes contain the compressed data size. Initialize the
  // uncompressed buffer.
  if (compressed_data_length < sizeof(uint64_t)) {
    return absl::InternalError("Data too short to contain compressed size.");
  }
  uint64_t uncompressed_buffer_size;
  std::memcpy(&uncompressed_buffer_size, compressed_data, sizeof(uint64_t));

  constexpr uint64_t kMaxUncompressedSize = 1ULL << 30;  // 1 GB
  if (uncompressed_buffer_size > kMaxUncompressedSize) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Uncompressed size %d exceeds maximum allowed size %d.",
                        uncompressed_buffer_size, kMaxUncompressedSize));
  }

  output->resize(uncompressed_buffer_size);

  // Decompress the data.
  uLongf uncompressed_size_ulongf =
      static_cast<uLongf>(uncompressed_buffer_size);
  int result = uncompress(
      output->data(), &uncompressed_size_ulongf,
      reinterpret_cast<const Bytef*>(compressed_data + sizeof(uint64_t)),
      compressed_data_length - sizeof(uint64_t));
  switch (result) {
    case Z_OK:
      return absl::OkStatus();
    case Z_BUF_ERROR:
      return absl::InternalError("Output buffer was not large enough.");
    case Z_MEM_ERROR:
      return absl::InternalError("Not enough memory to decompress.");
    case Z_DATA_ERROR:
      return absl::InternalError("Invalid or incomplete compressed data.");
    default:
      return absl::InternalError("Unknown decompression error " +
                                 std::to_string(result));
  }
}

absl::Status ReadSectionIntoHfTokenizerJsonData(
    const std::string& litertlm_path, uint64_t begin_offset,
    uint64_t end_offset, std::string* output) {
  std::vector<uint8_t> compressed_data;
  ABSL_RETURN_IF_ERROR(ReadSectionIntoBinaryData(litertlm_path,  // NOLINT
                                                 begin_offset, end_offset,
                                                 &compressed_data));

  std::vector<uint8_t> uncompressed_data;
  ABSL_RETURN_IF_ERROR(DecompressData(compressed_data.data(),  // NOLINT
                                      compressed_data.size(),
                                      &uncompressed_data));
  output->assign(reinterpret_cast<char*>(uncompressed_data.data()),
                 uncompressed_data.size());

  return absl::OkStatus();
}

// Aliases to help disambiguate the overload of ReadTFLiteFromSection.
using TFLiteSectionReaderFn = absl::Status (*)(
    const std::string&, int, std::unique_ptr<tflite::FlatBufferModel>*);

using TFLiteSectionReaderWithMemoryMapFn = absl::Status (*)(
    const std::string&, int, std::unique_ptr<tflite::FlatBufferModel>*,
    std::unique_ptr<MemoryMappedFile>*);

absl::Status ReadTFLiteFileFromSection(
    const std::string& litertlm_path, int section_idx,
    std::unique_ptr<tflite::FlatBufferModel>* tflite_model,
    std::unique_ptr<MemoryMappedFile>* mapped_file) {
  return ReadValueTFromSection<AnySectionDataType_TFLiteModel,
                               std::unique_ptr<tflite::FlatBufferModel>,
                               std::unique_ptr<MemoryMappedFile>*>(
      litertlm_path, section_idx, tflite_model,
      std::function<absl::Status(const std::string&, uint64_t, uint64_t,
                                 std::unique_ptr<tflite::FlatBufferModel>*,
                                 std::unique_ptr<MemoryMappedFile>*)>(
          ReadSectionIntoTFLiteMappedFile),
      std::forward<std::unique_ptr<MemoryMappedFile>*>(mapped_file));
}

absl::Status ReadTFLiteFileFromSection(
    const std::string& litertlm_path, int section_idx,
    std::unique_ptr<tflite::FlatBufferModel>* tflite_model) {
  return ReadValueTFromSection<AnySectionDataType_TFLiteModel,
                               std::unique_ptr<tflite::FlatBufferModel>>(
      litertlm_path, section_idx, tflite_model,
      std::function<absl::Status(const std::string&, uint64_t, uint64_t,
                                 std::unique_ptr<tflite::FlatBufferModel>*)>(
          ReadSectionIntoTFLite));
}

absl::Status ReadLlmMetadataFromSection(const std::string& litertlm_path,
                                        int section_idx,
                                        LlmMetadata* llm_metadata) {
  return ReadValueTFromSection<AnySectionDataType_LlmMetadataProto,
                               LlmMetadata>(
      litertlm_path, section_idx, llm_metadata,
      std::function<absl::Status(const std::string&, uint64_t, uint64_t,
                                 LlmMetadata*)>(ReadSectionIntoLlmMetadata));
}

absl::Status ReadSPTokenizerFromSection(
    const std::string& litertlm_path, int section_idx,
    sentencepiece::SentencePieceProcessor* sp_proc) {
  return ReadValueTFromSection<AnySectionDataType_SP_Tokenizer,
                               sentencepiece::SentencePieceProcessor>(
      litertlm_path, section_idx, sp_proc,
      std::function<absl::Status(const std::string&, uint64_t, uint64_t,
                                 sentencepiece::SentencePieceProcessor*)>(
          ReadSectionIntoSPTokenizer));
}

absl::Status ReadHfTokenizerJsonFromSection(const std::string& litertlm_path,
                                            int section_idx,
                                            std::string* tokenizer_json) {
  return ReadValueTFromSection<AnySectionDataType_HF_Tokenizer_Zlib,
                               std::string>(
      litertlm_path, section_idx, tokenizer_json,
      std::function<absl::Status(const std::string&, uint64_t, uint64_t,
                                 std::string*)>(
          ReadSectionIntoHfTokenizerJsonData));
}

absl::Status ReadBinaryDataFromSection(const std::string& litertlm_path,
                                       int section_idx,
                                       std::vector<uint8_t>* data) {
  return ReadValueTFromSection<AnySectionDataType_GenericBinaryData,
                               std::vector<uint8_t>>(
      litertlm_path, section_idx, data,
      std::function<absl::Status(const std::string&, uint64_t, uint64_t,
                                 std::vector<uint8_t>*)>(
          ReadSectionIntoBinaryData));
}

template <AnySectionDataType SectionT, typename T, typename Callable,
          typename... Args>
absl::Status ReadAnyT(const std::string& litertlm_path, T* data,
                      Callable&& read_data_from_section,
                      Args&&... additional_args) {
  LitertlmHeader header;

  // Read the header information.
  ABSL_RETURN_IF_ERROR(
      ReadHeaderFromLiteRTLM(litertlm_path, &header));  // NOLINT

  // Search for the first section with the specified type.
  auto sections = header.metadata->section_metadata()->objects();
  int section_index = -1;
  for (size_t i = 0; i < sections->size(); ++i) {
    const SectionObject* section = sections->Get(i);
    if (section->data_type() == SectionT) {
      section_index = static_cast<int>(i);
      break;
    }
  }

  if (section_index == -1) {
    return absl::NotFoundError("No matching section found in the file.");
  }

  // Read the data from the found section.
  return std::forward<Callable>(read_data_from_section)(
      litertlm_path, section_index, data,
      std::forward<Args>(additional_args)...);
}

// Instantiation of ReadAnyT for TFLite models.
absl::Status ReadAnyTFLiteFile(
    const std::string& litertlm_path,
    std::unique_ptr<tflite::FlatBufferModel>* tflite_model,
    std::unique_ptr<MemoryMappedFile>* mapped_file) {
  return ReadAnyT<
      AnySectionDataType_TFLiteModel, std::unique_ptr<tflite::FlatBufferModel>,
      TFLiteSectionReaderWithMemoryMapFn, std::unique_ptr<MemoryMappedFile>*>(
      litertlm_path, tflite_model,
      static_cast<TFLiteSectionReaderWithMemoryMapFn>(
          ReadTFLiteFileFromSection),
      std::forward<std::unique_ptr<MemoryMappedFile>*>(mapped_file));
}

absl::Status ReadAnyTFLiteFile(
    const std::string& litertlm_path,
    std::unique_ptr<tflite::FlatBufferModel>* tflite_model) {
  return ReadAnyT<AnySectionDataType_TFLiteModel,
                  std::unique_ptr<tflite::FlatBufferModel>>(
      litertlm_path, tflite_model,
      static_cast<TFLiteSectionReaderFn>(ReadTFLiteFileFromSection));
}

// Instantiation of ReadAnyT for LlmMetadata.
absl::Status ReadAnyLlmMetadata(const std::string& litertlm_path,
                                LlmMetadata* llm_metadata) {
  return ReadAnyT<AnySectionDataType_LlmMetadataProto, LlmMetadata>(
      litertlm_path, llm_metadata,
      std::function<absl::Status(const std::string&, int, LlmMetadata*)>(
          ReadLlmMetadataFromSection));
}

// Instantiation of ReadAnyT for LlmMetadata.
absl::Status ReadAnySPTokenizer(
    const std::string& litertlm_path,
    sentencepiece::SentencePieceProcessor* sp_proc) {
  return ReadAnyT<AnySectionDataType_SP_Tokenizer,
                  sentencepiece::SentencePieceProcessor>(
      litertlm_path, sp_proc,
      std::function<absl::Status(const std::string&, int,
                                 sentencepiece::SentencePieceProcessor*)>(
          ReadSPTokenizerFromSection));
}

// Read any binary data from the file (convenience function if the caller knows
// that only 1 binary data block exists in the LiteRT-LM file).
absl::Status ReadAnyBinaryData(const std::string& litertlm_path,
                               std::vector<uint8_t>* data) {
  return ReadAnyT<AnySectionDataType_GenericBinaryData, std::vector<uint8_t>>(
      litertlm_path, data,
      std::function<absl::Status(const std::string&, int,
                                 std::vector<uint8_t>*)>(
          ReadBinaryDataFromSection));
}

absl::Status ReadAnyHfTokenizerJson(const std::string& litertlm_path,
                                    std::string* tokenizer_json) {
  return ReadAnyT<AnySectionDataType_HF_Tokenizer_Zlib, std::string>(
      litertlm_path, tokenizer_json,
      std::function<absl::Status(const std::string&, int, std::string*)>(
          ReadHfTokenizerJsonFromSection));
}

}  // namespace schema
}  // namespace lm
}  // namespace litert
