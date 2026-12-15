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

#ifndef THIRD_PARTY_ODML_LITERT_LM_SCHEMA_CORE_LITERTLM_READ_H_
#define THIRD_PARTY_ODML_LITERT_LM_SCHEMA_CORE_LITERTLM_READ_H_

#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/util/memory_mapped_file.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "sentencepiece_processor.h"  // from @sentencepiece
#include "tflite/model_builder.h"  // from @litert

namespace litert {

namespace lm {

namespace schema {

using litert::lm::proto::LlmMetadata;

// Returns true if the content is a LiteRT-LM file.
//
// Args:
//   content: The content of the file to check.
//
// Returns:
//   True if the content is a LiteRT-LM file, false otherwise.
bool IsLiteRTLMFile(absl::string_view content);

// Returns true if the stream is a LiteRT-LM file.
//
// Args:
//   stream: The input stream to check.
//
// Returns:
//   True if the stream is a LiteRT-LM file, false otherwise.
bool IsLiteRTLMFile(std::istream& stream);

struct LitertlmHeader {
  std::unique_ptr<uint8_t[]> buffer;
  const LiteRTLMMetaData* metadata = nullptr;
  uint32_t major_version = 0;
  uint32_t minor_version = 0;
  uint32_t patch_version = 0;
  // The offset in the file where the header ends, as the file declares it:
  // the size of the preamble and the header flatbuffer together.
  uint64_t header_end_offset = 0;

  // Default constructor
  LitertlmHeader() = default;

  // Constructor that takes ownership of the buffer. The buffer must hold a
  // LiteRTLMMetaData FlatBuffer that is already verified, as it is not
  // verified here. ReadHeaderFromLiteRTLM() verifies the header that it reads.
  explicit LitertlmHeader(std::unique_ptr<uint8_t[]> buffer_);

  // Disable copy constructor and assignment operator to prevent incorrect
  // copying.
  LitertlmHeader(const LitertlmHeader&) = delete;
  LitertlmHeader& operator=(const LitertlmHeader&) = delete;

  // Add a move constructor and move assignment operator for proper transfer of
  // ownership
  LitertlmHeader(LitertlmHeader&& other) noexcept;
  LitertlmHeader& operator=(LitertlmHeader&& other) noexcept;

  // reset function. Like the constructor, it does not verify the buffer.
  void reset(std::unique_ptr<uint8_t[]> buffer_);

  ~LitertlmHeader() {
    // No need to delete, unique_ptr handles it.
  }
};

// The ReadHeaderFromLiteRTLM() overloads below verify the header's FlatBuffer
// before they return it. On success, the accessors of `header->metadata` do
// not read outside the header buffer, and
// `header->metadata->section_metadata()` is not null. A header that fails the
// verification gives an InvalidArgumentError.

// How `ReadHeaderFromLiteRTLM()` reads a header.
struct ReadHeaderOptions {
  // Whether to also verify where the header and its sections lie in the file.
  // Set this for a file that may be damaged or come from an untrusted source.
  //
  // A verified header ends within the first `kLitertlmBlockSizeBytes` of the
  // file and has non-overlapping sections after it. Anything else is an
  // InvalidArgumentError, and so is a file that ends before its header does.
  bool verify = false;

  // The size of the whole file in bytes, if known. With `verify`, the header
  // and every section must then lie inside the file. The variant that takes a
  // path finds the size itself.
  std::optional<uint64_t> file_size;
};

// Reads the LiteRTLM file header starting at `data`. It is assumed
// that this function can read up to `length` bytes starting at `data`.
//
// Args:
//   data: The pointer to some buffer we can read from.
//   length: The number of bytes that it is valid to read from starting at
//           `data`
//   header: The LitertlmHeader struct with populated schema data.
//   options: How to read the header. By default only its FlatBuffer is
//            verified.
//
// Returns:
//   absl::OkStatus() if the file was read successfully, or an error status
//   otherwise.
absl::Status ReadHeaderFromLiteRTLM(const void* data, size_t length,
                                    LitertlmHeader* header,
                                    const ReadHeaderOptions& options = {});

// Reads the LiteRTLM file from the given path and populates a header
// data structure (allocating and owning data for the header).
//
// Args:
//   litertlm_path: The path to the LiteRTLM file.
//   header: The LitertlmHeader struct with populated schema data.
//   options: How to read the header. By default only its FlatBuffer is
//            verified.
//
// Returns:
//   absl::OkStatus() if the file was read successfully, or an error status
//   otherwise.
absl::Status ReadHeaderFromLiteRTLM(const std::string& litertlm_path,
                                    LitertlmHeader* header,
                                    const ReadHeaderOptions& options = {});

// Reads the LiteRTLM file from the given istream and populates a header
// data structure (allocating and owning data for the header).
//
// Args:
//   litertlm_stream: The input stream to the LiteRTLM file.
//   header: The LitertlmHeader struct with populated schema data.
//   options: How to read the header. By default only its FlatBuffer is
//            verified.
//
// Returns:
//   absl::OkStatus() if the file was read successfully, or an error status
//   otherwise.
absl::Status ReadHeaderFromLiteRTLM(std::istream& litertlm_stream,
                                    LitertlmHeader* header,
                                    const ReadHeaderOptions& options = {});

// Read a TF Lite file from the specified section in the LiteRT-LM file.
// Returns InvalidArgumentError if no TFLite is found in that section.
// TFLite libraries expect a caller-provided buffer, so the convention
// here is: we read the TF Lite at the given section from the LiteRT-LM
// file. Upon return, the caller provided mapped_file will be the holder
// of the mmapped buffer (assigned to the passed object via move operations).
absl::Status ReadTFLiteFileFromSection(
    const std::string& litertlm_path, int section_idx,
    std::unique_ptr<tflite::FlatBufferModel>* tflite_model,
    std::unique_ptr<MemoryMappedFile>* mapped_file);

// Read a TF Lite file from the specified section in the LiteRT-LM file.
// Returns InvalidArgumentError if no TFLite is found in that section.
// In this version, the FlatBufferModel creates and owns an Allocation
// that holds the memory for the TFLite model.
absl::Status ReadTFLiteFileFromSection(
    const std::string& litertlm_path, int section_idx,
    std::unique_ptr<tflite::FlatBufferModel>* tflite_model);

// Read any TF Lite from the file (convenience function if the caller knows
// that only 1 TF Lite file exists in the LiteRT-LM file). This function will
// not return an error if there are more than 1 TF Lite sections.
// See above for semantics of the mapped_file.
absl::Status ReadAnyTFLiteFile(
    const std::string& litertlm_path,
    std::unique_ptr<tflite::FlatBufferModel>* tflite_model,
    std::unique_ptr<MemoryMappedFile>* mapped_file);

// Read any TF Lite from the file (convenience function if the caller knows
// that only 1 TF Lite file exists in the LiteRT-LM file). This function will
// not return an error if there are more than 1 TF Lite sections.
// Same semantics as above (FlatBufferModel creates and owns the allocation).
absl::Status ReadAnyTFLiteFile(
    const std::string& litertlm_path,
    std::unique_ptr<tflite::FlatBufferModel>* tflite_model);

// Read a LlmMetadata from the specified section in the LiteRT-LM file.
// Returns InvalidArgumentError if no LlmMetadata are found in that section.
absl::Status ReadLlmMetadataFromSection(const std::string& litertlm_path,
                                        int section_idx,
                                        LlmMetadata* llm_metadata);

// Read any LlmMetadata from the file (convenience function if the caller
// knows that only 1 LlmMetadata proto exists in the LiteRT-LM file).
absl::Status ReadAnyLlmMetadata(const std::string& litertlm_path,
                                LlmMetadata* llm_metadata);

// Read a SP Tokenizer from the specified section in the LiteRT-LM file.
// Returns InvalidArgumentError if no SP Tokenizer is found in that section.
absl::Status ReadSPTokenizerFromSection(
    const std::string& litertlm_path, int section_idx,
    sentencepiece::SentencePieceProcessor* sp_proc);

// Read any SP Tokenizer from the file (convenience function if the caller knows
// that only 1 SP Tokenizer exists in the LiteRT-LM file).
absl::Status ReadAnySPTokenizer(const std::string& litertlm_path,
                                sentencepiece::SentencePieceProcessor* sp_proc);

// Read a HuggingFace tokenizer JSON config from the specified section in the
// LiteRT-LM file. Returns InvalidArgumentError if the HF tokenizer JSON is not
// found in that section.
absl::Status ReadHfTokenizerJsonFromSection(const std::string& litertlm_path,
                                            int section_idx,
                                            std::string* tokenizer_json);

// Read any HuggingFace tokenizer JSON config from the file (convenience
// function if the caller knows that only 1 HF tokenizer JSON config exists in
// the LiteRT-LM file).
absl::Status ReadAnyHfTokenizerJson(const std::string& litertlm_path,
                                    std::string* tokenizer_json);

// Read binary data from the specified section in the LiteRT-LM file.
// Returns InvalidArgumentError if binary data is not found in that section.
absl::Status ReadBinaryDataFromSection(const std::string& litertlm_path,
                                       int section_idx,
                                       std::vector<uint8_t>* data);

// Read any binary data from the file (convenience function if the caller knows
// that only 1 binary data block exists in the LiteRT-LM file).
absl::Status ReadAnyBinaryData(const std::string& litertlm_path,
                               std::vector<uint8_t>* data);

// Decompressed Zlib data. The first uint64_t bytes should contain the
// uncompressed data size, the remaining bytes contain the compressed data.
absl::Status DecompressData(const uint8_t* compressed_data,
                            size_t compressed_data_length,
                            std::vector<uint8_t>* output);

}  // end namespace schema
}  // end namespace lm
}  // end namespace litert

#endif  // THIRD_PARTY_ODML_LITERT_LM_SCHEMA_CORE_LITERTLM_READ_H_
