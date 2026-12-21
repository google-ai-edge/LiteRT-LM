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

#include "runtime/util/litert_lm_loader.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>  // NOLINT: Required for path manipulation.
#include <fstream>
#include <functional>
#include <ios>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "google/protobuf/any.pb.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/log_severity.h"  // from @com_google_absl
#include "absl/log/scoped_mock_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "runtime/components/model_resources.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "runtime/proto/any2any_model_type.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/speech2text_metadata.pb.h"
#include "runtime/proto/speech2text_model_type.pb.h"
#include "runtime/proto/text2image_metadata.pb.h"
#include "runtime/proto/text2speech_metadata.pb.h"
#include "runtime/util/memory_mapped_file.h"
#include "runtime/util/scoped_file.h"
#include "schema/core/litertlm_header.h"
#include "schema/core/litertlm_header_schema_generated.h"

namespace litert::lm {

namespace {

using ::testing::status::StatusIs;

void WriteDummyModelFile(
    const std::string& path,
    flatbuffers::Offset<schema::LiteRTLMMetaData> metadata_offset,
    flatbuffers::FlatBufferBuilder& builder) {
  builder.Finish(metadata_offset);
  std::ofstream file(path, std::ios::binary);
  // Write magic number
  file.write("LITERTLM", 8);
  // Write major version
  uint32_t major_version = 1;
  file.write(reinterpret_cast<const char*>(&major_version), sizeof(uint32_t));
  // Write minor version
  uint32_t minor_version = 0;
  file.write(reinterpret_cast<const char*>(&minor_version), sizeof(uint32_t));
  // Write patch version
  uint32_t patch_version = 0;
  file.write(reinterpret_cast<const char*>(&patch_version), sizeof(uint32_t));
  // Write 4 bytes of padding
  uint32_t padding = 0;
  file.write(reinterpret_cast<const char*>(&padding), sizeof(uint32_t));
  // Write header end offset (32 + metadata size)
  uint64_t header_end_offset = 32 + builder.GetSize();
  file.write(reinterpret_cast<const char*>(&header_end_offset),
             sizeof(uint64_t));
  // Write metadata
  file.write(reinterpret_cast<const char*>(builder.GetBufferPointer()),
             builder.GetSize());
}

void WriteDummyModelFile(const std::string& path,
                         const flatbuffers::FlatBufferBuilder& builder,
                         uint64_t large_decompression_size = 0) {
  std::ofstream file(path, std::ios::binary);
  file.write("LITERTLM", 8);
  uint32_t major = 1;
  uint32_t minor = 0;
  uint32_t patch = 0;
  uint32_t padding = 0;
  file.write(reinterpret_cast<const char*>(&major), 4);
  file.write(reinterpret_cast<const char*>(&minor), 4);
  file.write(reinterpret_cast<const char*>(&patch), 4);
  file.write(reinterpret_cast<const char*>(&padding), 4);

  uint64_t header_size = builder.GetSize();
  uint64_t header_end_offset = 32 + header_size;
  file.write(reinterpret_cast<const char*>(&header_end_offset), 8);

  file.write(reinterpret_cast<const char*>(builder.GetBufferPointer()),
             header_size);

  if (large_decompression_size > 0) {
    file.write(reinterpret_cast<const char*>(&large_decompression_size),
               sizeof(large_decompression_size));
  }
  file.close();
}

TEST(LitertLmLoaderTest, InitializeWithInvalidOffsets) {
  auto test_file_path =
      std::filesystem::path(::testing::TempDir()) / "invalid_offsets.litertlm";

  flatbuffers::FlatBufferBuilder builder(1024);
  auto section_object = schema::CreateSectionObject(
      builder, 0, 100, 50,
      schema::AnySectionDataType_TFLiteModel);  // begin > end
  std::vector<flatbuffers::Offset<schema::SectionObject>> sections;
  sections.push_back(section_object);
  auto sections_vector = builder.CreateVector(sections);
  auto section_metadata =
      schema::CreateSectionMetadata(builder, sections_vector);
  auto metadata = schema::CreateLiteRTLMMetaData(builder, 0, section_metadata);

  WriteDummyModelFile(test_file_path.string(), metadata, builder);

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryMappedFile> mapped_file,
                       MemoryMappedFile::Create(test_file_path.string()));

  auto shared_mapped_file =
      std::shared_ptr<MemoryMappedFile>(std::move(mapped_file));
  EXPECT_THAT(LitertLmLoader::Create(shared_mapped_file),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       ::testing::HasSubstr("invalid offsets")));
}

TEST(LitertLmLoaderTest, GetSectionLocationNotFound) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryMappedFile> mapped_file,
                       MemoryMappedFile::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader_ptr,
                       LitertLmLoader::Create(std::move(mapped_file)));
  auto& loader = *loader_ptr;

  BufferKey embedder_key(schema::AnySectionDataType_TFLiteModel,
                         proto::LlmMetadata::TF_LITE_EMBEDDER);
  EXPECT_THAT(loader.GetSectionLocation(embedder_key),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(LitertLmLoaderTest, GetEmbeddingMetadataSuccess) {
  auto test_file_path = std::filesystem::path(::testing::TempDir()) /
                        "test_embedding_metadata.litertlm";
  flatbuffers::FlatBufferBuilder builder(1024);
  auto section_object = schema::CreateSectionObject(
      builder, 0, 32, 64, schema::AnySectionDataType_EmbeddingMetadataProto);
  std::vector<flatbuffers::Offset<schema::SectionObject>> sections;
  sections.push_back(section_object);
  auto sections_vector = builder.CreateVector(sections);
  auto section_metadata =
      schema::CreateSectionMetadata(builder, sections_vector);
  auto metadata = schema::CreateLiteRTLMMetaData(builder, 0, section_metadata);

  WriteDummyModelFile(test_file_path.string(), metadata, builder);

  ASSERT_OK_AND_ASSIGN(auto model_file,
                       ScopedFile::Open(test_file_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader,
                       LitertLmLoader::Create(std::move(model_file)));
  EXPECT_TRUE(loader->GetEmbeddingMetadata().has_value());
  EXPECT_EQ(loader->GetEmbeddingMetadata()->Size(), 32);
  // A container whose only capability section is EmbeddingMetadata has no
  // LlmMetadata.
  EXPECT_FALSE(loader->HasLlmMetadata());
}

TEST(LitertLmLoaderTest, HasLlmMetadataForLlmFile) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  ASSERT_OK_AND_ASSIGN(auto model_file, ScopedFile::Open(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader,
                       LitertLmLoader::Create(std::move(model_file)));
  EXPECT_TRUE(loader->HasLlmMetadata());
  EXPECT_GT(loader->GetLlmMetadata().Size(), 0);
}

TEST(LitertLmLoaderTest, InitializeWithSentencePieceFile) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  ASSERT_OK_AND_ASSIGN(auto model_file, ScopedFile::Open(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader_ptr,
                       LitertLmLoader::Create(std::move(model_file)));
  auto& loader = *loader_ptr;
  EXPECT_FALSE(loader.GetHuggingFaceTokenizer());
  EXPECT_GT(loader.GetSentencePieceTokenizer()->Size(), 0);
  EXPECT_GT(
      loader.GetTFLiteModel(proto::LlmMetadata::TF_LITE_PREFILL_DECODE).Size(),
      0);
  EXPECT_GT(loader.GetLlmMetadata().Size(), 0);
  // Try to get non-existent TFLite model.
  EXPECT_EQ(loader.GetTFLiteModel(proto::LlmMetadata::TF_LITE_EMBEDDER).Size(),
            0);
}

TEST(LitertLmLoaderTest, InitializeWithHuggingFaceFile) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_hf_tokenizer.litertlm";
  ASSERT_OK_AND_ASSIGN(auto model_file, ScopedFile::Open(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader_ptr,
                       LitertLmLoader::Create(std::move(model_file)));
  auto& loader = *loader_ptr;
  ASSERT_GT(loader.GetHuggingFaceTokenizer()->Size(), 0);
  ASSERT_FALSE(loader.GetSentencePieceTokenizer());
}

TEST(LitertLmLoaderTest, InitializeWithMemoryMappedFile) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryMappedFile> mapped_file,
                       MemoryMappedFile::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader_ptr,
                       LitertLmLoader::Create(std::move(mapped_file)));
  auto& loader = *loader_ptr;
  EXPECT_FALSE(loader.GetHuggingFaceTokenizer());
  EXPECT_GT(loader.GetSentencePieceTokenizer()->Size(), 0);
  EXPECT_GT(
      loader.GetTFLiteModel(proto::LlmMetadata::TF_LITE_PREFILL_DECODE).Size(),
      0);
  EXPECT_GT(loader.GetLlmMetadata().Size(), 0);
  EXPECT_EQ(loader.GetTFLiteModel(proto::LlmMetadata::TF_LITE_EMBEDDER).Size(),
            0);
}

TEST(LitertLmLoaderTest, GetSectionLocationSizeMatch) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryMappedFile> mapped_file,
                       MemoryMappedFile::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader_ptr,
                       LitertLmLoader::Create(std::move(mapped_file)));
  auto& loader = *loader_ptr;

  BufferKey sp_key(schema::AnySectionDataType_SP_Tokenizer);
  ASSERT_OK_AND_ASSIGN(auto sp_location, loader.GetSectionLocation(sp_key));
  EXPECT_EQ(sp_location.second - sp_location.first,
            loader.GetSentencePieceTokenizer()->Size());

  BufferKey model_key(schema::AnySectionDataType_TFLiteModel,
                      proto::LlmMetadata::TF_LITE_PREFILL_DECODE);
  ASSERT_OK_AND_ASSIGN(auto model_location,
                       loader.GetSectionLocation(model_key));
  EXPECT_EQ(
      model_location.second - model_location.first,
      loader.GetTFLiteModel(proto::LlmMetadata::TF_LITE_PREFILL_DECODE).Size());

  BufferKey metadata_key(schema::AnySectionDataType_LlmMetadataProto);
  ASSERT_OK_AND_ASSIGN(auto metadata_location,
                       loader.GetSectionLocation(metadata_key));
  EXPECT_EQ(metadata_location.second - metadata_location.first,
            loader.GetLlmMetadata().Size());
}

TEST(LitertLmLoaderTest, GetHuggingFaceTokenizerLargeDecompressionSize) {
  flatbuffers::FlatBufferBuilder builder;

  auto section_object = schema::CreateSectionObject(
      builder, 0, 0, 8, schema::AnySectionDataType_HF_Tokenizer_Zlib);
  std::vector<flatbuffers::Offset<schema::SectionObject>>
      section_objects_vector = {section_object};
  auto section_metadata_offset = schema::CreateSectionMetadata(
      builder, builder.CreateVector(section_objects_vector));
  auto root_offset =
      schema::CreateLiteRTLMMetaData(builder, 0, section_metadata_offset);
  builder.Finish(root_offset);

  size_t header_size = builder.GetSize();
  size_t total_header_size = 32 + header_size;

  builder.Clear();
  section_object = schema::CreateSectionObject(
      builder, 0, total_header_size, total_header_size + 8,
      schema::AnySectionDataType_HF_Tokenizer_Zlib);
  section_objects_vector = {section_object};
  section_metadata_offset = schema::CreateSectionMetadata(
      builder, builder.CreateVector(section_objects_vector));
  root_offset =
      schema::CreateLiteRTLMMetaData(builder, 0, section_metadata_offset);
  builder.Finish(root_offset);

  auto header_path =
      std::filesystem::path(::testing::TempDir()) / "large_decompression.bin";
  uint64_t large_size = 1024ULL * 1024ULL * 1024ULL + 1ULL;  // 1GB + 1 byte
  WriteDummyModelFile(header_path.string(), builder, large_size);

  ASSERT_OK_AND_ASSIGN(auto model_file,
                       ScopedFile::Open(header_path.string()));

  ASSERT_OK_AND_ASSIGN(auto loader,
                       LitertLmLoader::Create(std::move(model_file)));

  auto tokenizer = loader->GetHuggingFaceTokenizer();
  EXPECT_FALSE(tokenizer.has_value());
}

TEST(LitertLmLoaderTest, GetTfLiteModelSectionHints) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm_with_section_hints.litertlm";
  ASSERT_OK_AND_ASSIGN(auto model_file, ScopedFile::Open(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader_ptr,
                       LitertLmLoader::Create(std::move(model_file)));
  auto& loader = *loader_ptr;

  EXPECT_EQ(loader.GetTFLiteModelPreferActivationType(
                proto::LlmMetadata::TF_LITE_PREFILL_DECODE),
            "fp16");
  EXPECT_EQ(loader.GetTFLiteModelBackendConstraint(
                proto::LlmMetadata::TF_LITE_PREFILL_DECODE),
            "cpu");
}

TEST(LitertLmLoaderTest, GetScopedFileSuccess) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  ASSERT_OK_AND_ASSIGN(auto model_file, ScopedFile::Open(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader_ptr,
                       LitertLmLoader::Create(std::move(model_file)));
  auto& loader = *loader_ptr;

  ASSERT_OK_AND_ASSIGN(std::reference_wrapper<ScopedFile> file_ref,
                       loader.GetScopedFile());
  EXPECT_TRUE(file_ref.get().IsValid());
}

TEST(LitertLmLoaderTest, GetScopedFileFailure) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryMappedFile> mapped_file,
                       MemoryMappedFile::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader_ptr,
                       LitertLmLoader::Create(std::move(mapped_file)));
  auto& loader = *loader_ptr;

  EXPECT_THAT(
      loader.GetScopedFile(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               ::testing::HasSubstr("Model source is not a ScopedFile")));
}

TEST(LitertLmLoaderTest, GetSharedScopedFileSuccess) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  ASSERT_OK_AND_ASSIGN(auto model_file, ScopedFile::Open(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader_ptr,
                       LitertLmLoader::Create(std::move(model_file)));
  auto& loader = *loader_ptr;

  ASSERT_OK_AND_ASSIGN(std::shared_ptr<ScopedFile> shared_file,
                       loader.GetSharedScopedFile());
  ASSERT_NE(shared_file, nullptr);
  EXPECT_TRUE(shared_file->IsValid());
}

TEST(LitertLmLoaderTest, GetSharedScopedFileFailure) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryMappedFile> mapped_file,
                       MemoryMappedFile::Create(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader_ptr,
                       LitertLmLoader::Create(std::move(mapped_file)));
  auto& loader = *loader_ptr;

  EXPECT_THAT(
      loader.GetSharedScopedFile(),
      StatusIs(absl::StatusCode::kInvalidArgument,
               ::testing::HasSubstr("Model source is not a ScopedFile")));
}

TEST(LitertLmLoaderTest, MissingSectionLogsHumanReadableEnumName) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  ASSERT_OK_AND_ASSIGN(auto model_file, ScopedFile::Open(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader_ptr,
                       LitertLmLoader::Create(std::move(model_file)));

  absl::ScopedMockLog log;
  EXPECT_CALL(
      log,
      Log(absl::LogSeverity::kWarning, ::testing::_,
          ::testing::HasSubstr("Section not found: ExecutorMetadataProto")))
      .Times(1);

  log.StartCapturingLogs();
  EXPECT_FALSE(loader_ptr->GetExecutorMetadata().has_value());
}

// Writes a model file whose header declares a per-layer embedder section that
// extends well past the end of the file, so the section is present in the
// header but can never be mapped.
absl::StatusOr<std::string> WriteTruncatedPerLayerEmbedderModelFile(
    const std::string& file_name) {
  auto test_file_path = std::filesystem::path(::testing::TempDir()) / file_name;

  flatbuffers::FlatBufferBuilder builder(1024);
  auto model_type = schema::CreateKeyValuePair(
      builder, "model_type",
      TfLiteModelTypeToWireString(
          proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER));
  auto items = builder.CreateVector(
      std::vector<flatbuffers::Offset<schema::KeyValuePair>>{model_type});
  auto section = schema::CreateSectionObject(
      builder, items, /*begin_offset=*/32, /*end_offset=*/1 << 20,
      schema::AnySectionDataType_TFLiteModel);
  auto section_metadata = schema::CreateSectionMetadata(
      builder,
      builder.CreateVector(
          std::vector<flatbuffers::Offset<schema::SectionObject>>{section}));
  auto metadata = schema::CreateLiteRTLMMetaData(builder, 0, section_metadata);
  WriteDummyModelFile(test_file_path.string(), metadata, builder);
  if (!std::filesystem::exists(test_file_path)) {
    return absl::InternalError("Failed to write test model file.");
  }
  return test_file_path.string();
}

TEST(LitertLmLoaderTest, GetSectionBufferReportsMapFailureAsError) {
  ASSERT_OK_AND_ASSIGN(
      const std::string model_path,
      WriteTruncatedPerLayerEmbedderModelFile(
          "truncated_per_layer_embedder_scoped_file.litertlm"));
  ASSERT_OK_AND_ASSIGN(auto model_file, ScopedFile::Open(model_path));
  ASSERT_OK_AND_ASSIGN(auto loader,
                       LitertLmLoader::Create(std::move(model_file)));

  // The section exists in the header, so a mapping failure must not look like
  // a missing section.
  BufferKey per_layer_key(schema::AnySectionDataType_TFLiteModel,
                          proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER);
  EXPECT_TRUE(loader->HasSection(per_layer_key));
  EXPECT_TRUE(
      loader->HasTFLiteModel(proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER));
  ASSERT_OK(loader->GetSectionLocation(per_layer_key));
  EXPECT_THAT(loader->GetSectionBuffer(per_layer_key),
              StatusIs(absl::StatusCode::kInternal));
  // The lossy legacy accessor still degrades to an empty buffer.
  EXPECT_EQ(
      loader->GetTFLiteModel(proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER)
          .Size(),
      0);

  // A genuinely absent section is still reported as kNotFound.
  BufferKey embedder_key(schema::AnySectionDataType_TFLiteModel,
                         proto::LlmMetadata::TF_LITE_EMBEDDER);
  EXPECT_FALSE(loader->HasSection(embedder_key));
  EXPECT_FALSE(loader->HasTFLiteModel(proto::LlmMetadata::TF_LITE_EMBEDDER));
  EXPECT_THAT(loader->GetSectionBuffer(embedder_key),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(LitertLmLoaderTest, GetSectionBufferRejectsSectionPastMappedFile) {
  ASSERT_OK_AND_ASSIGN(const std::string model_path,
                       WriteTruncatedPerLayerEmbedderModelFile(
                           "truncated_per_layer_embedder_mmap.litertlm"));
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryMappedFile> mapped_file,
                       MemoryMappedFile::Create(model_path));
  ASSERT_OK_AND_ASSIGN(auto loader,
                       LitertLmLoader::Create(std::move(mapped_file)));

  BufferKey per_layer_key(schema::AnySectionDataType_TFLiteModel,
                          proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER);
  EXPECT_THAT(loader->GetSectionBuffer(per_layer_key),
              StatusIs(absl::StatusCode::kOutOfRange));
  EXPECT_EQ(
      loader->GetTFLiteModel(proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER)
          .Size(),
      0);

  BufferKey embedder_key(schema::AnySectionDataType_TFLiteModel,
                         proto::LlmMetadata::TF_LITE_EMBEDDER);
  EXPECT_THAT(loader->GetSectionBuffer(embedder_key),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(LitertLmLoaderTest, ZeroByteSectionTreatedAsAbsent) {
  auto test_file_path = std::filesystem::path(::testing::TempDir()) /
                        "zero_byte_section.litertlm";

  flatbuffers::FlatBufferBuilder builder(1024);
  auto model_type = schema::CreateKeyValuePair(
      builder, "model_type",
      TfLiteModelTypeToWireString(
          proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER));
  auto items = builder.CreateVector(
      std::vector<flatbuffers::Offset<schema::KeyValuePair>>{model_type});
  auto section = schema::CreateSectionObject(
      builder, items, /*begin_offset=*/0, /*end_offset=*/0,
      schema::AnySectionDataType_TFLiteModel);
  auto section_metadata = schema::CreateSectionMetadata(
      builder,
      builder.CreateVector(
          std::vector<flatbuffers::Offset<schema::SectionObject>>{section}));
  auto metadata = schema::CreateLiteRTLMMetaData(builder, 0, section_metadata);
  WriteDummyModelFile(test_file_path.string(), metadata, builder);

  ASSERT_OK_AND_ASSIGN(auto model_file,
                       ScopedFile::Open(test_file_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader,
                       LitertLmLoader::Create(std::move(model_file)));

  BufferKey per_layer_key(schema::AnySectionDataType_TFLiteModel,
                          proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER);
  EXPECT_FALSE(loader->HasSection(per_layer_key));
  EXPECT_FALSE(
      loader->HasTFLiteModel(proto::LlmMetadata::TF_LITE_PER_LAYER_EMBEDDER));
  EXPECT_THAT(loader->GetSectionBuffer(per_layer_key),
              StatusIs(absl::StatusCode::kNotFound));
}

// A loader that reads from a ScopedFile maps each section from where the
// section begins in the file.
TEST(LitertLmLoaderTest, ScopedFileLoaderMapsSectionsThatAreNotAligned) {
  const uint64_t alignment = MemoryMappedFile::GetOffsetAlignment();
  auto test_file_path = std::filesystem::path(::testing::TempDir()) /
                        "unaligned_sections.litertlm";

  // Neither section begins at a multiple of `alignment`: the first one is in
  // the first `alignment` bytes of the file, the second one begins 5 bytes
  // after them.
  flatbuffers::FlatBufferBuilder builder(1024);
  auto section1 = schema::CreateSectionObject(
      builder, /*items=*/0, /*begin_offset=*/200, /*end_offset=*/216,
      schema::AnySectionDataType_LlmMetadataProto);
  auto section2 = schema::CreateSectionObject(
      builder, /*items=*/0, /*begin_offset=*/alignment + 5,
      /*end_offset=*/alignment + 37,
      schema::AnySectionDataType_Text2SpeechMetadataProto);
  auto section_metadata = schema::CreateSectionMetadata(
      builder, builder.CreateVector(
                   std::vector<flatbuffers::Offset<schema::SectionObject>>{
                       section1, section2}));
  auto metadata = schema::CreateLiteRTLMMetaData(builder, 0, section_metadata);
  WriteDummyModelFile(test_file_path.string(), metadata, builder);

  // The rest of the file holds bytes that depend on their offset, so that a
  // section that is read from another offset has other bytes.
  auto bytes_at = [](uint64_t begin, uint64_t end) {
    std::string bytes;
    for (uint64_t offset = begin; offset < end; ++offset) {
      bytes.push_back(static_cast<char>(offset % 251));
    }
    return bytes;
  };
  const uint64_t header_end = std::filesystem::file_size(test_file_path);
  ASSERT_LE(header_end, 200);
  {
    std::ofstream file(test_file_path.string(),
                       std::ios::binary | std::ios::app);
    const std::string payload = bytes_at(header_end, alignment + 37);
    file.write(payload.data(), payload.size());
  }

  ASSERT_OK_AND_ASSIGN(auto model_file,
                       ScopedFile::Open(test_file_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader,
                       LitertLmLoader::Create(std::move(model_file)));

  ASSERT_OK_AND_ASSIGN(auto section1_buffer,
                       loader->GetSectionBuffer(BufferKey(
                           schema::AnySectionDataType_LlmMetadataProto)));
  EXPECT_EQ(section1_buffer.StrView(), bytes_at(200, 216));
  ASSERT_OK_AND_ASSIGN(
      auto section2_buffer,
      loader->GetSectionBuffer(
          BufferKey(schema::AnySectionDataType_Text2SpeechMetadataProto)));
  EXPECT_EQ(section2_buffer.StrView(), bytes_at(alignment + 5, alignment + 37));
}

TEST(LitertLmLoaderTest, LoadCapabilityText2SpeechMetadataAndNamedSections) {
  auto test_file_path = std::filesystem::path(::testing::TempDir()) /
                        "text2speech_capability_model.litertlm";

  flatbuffers::FlatBufferBuilder builder(1024);

  // Section 0: Text2SpeechMetadataProto
  auto text2speech_meta_section = schema::CreateSectionObject(
      builder, /*items=*/0, /*begin_offset=*/200, /*end_offset=*/216,
      schema::AnySectionDataType_Text2SpeechMetadataProto);

  // Section 1: GenericBinaryData with items metadata (name = "af_heart")
  // NB: the value must be a std::string; a const char* selects the generic
  // CreateKeyValuePair template, which leaves the value union unset.
  const std::string voice1_name = "af_heart";
  auto voice1_kv = schema::CreateKeyValuePair(builder, "name", voice1_name);
  auto voice1_items = builder.CreateVector(
      std::vector<flatbuffers::Offset<schema::KeyValuePair>>{voice1_kv});
  auto voice1_section = schema::CreateSectionObject(
      builder, voice1_items, /*begin_offset=*/216, /*end_offset=*/232,
      schema::AnySectionDataType_GenericBinaryData);

  // Section 2: GenericBinaryData with items metadata (name = "am_adam")
  const std::string voice2_name = "am_adam";
  auto voice2_kv = schema::CreateKeyValuePair(builder, "name", voice2_name);
  auto voice2_items = builder.CreateVector(
      std::vector<flatbuffers::Offset<schema::KeyValuePair>>{voice2_kv});
  auto voice2_section = schema::CreateSectionObject(
      builder, voice2_items, /*begin_offset=*/232, /*end_offset=*/264,
      schema::AnySectionDataType_GenericBinaryData);

  // Section 3: TFLiteModel with model_type = "tf_lite_acoustic"
  const std::string acoustic_model_type = "tf_lite_acoustic";
  auto acoustic_kv =
      schema::CreateKeyValuePair(builder, "model_type", acoustic_model_type);
  auto acoustic_items = builder.CreateVector(
      std::vector<flatbuffers::Offset<schema::KeyValuePair>>{acoustic_kv});
  auto acoustic_section = schema::CreateSectionObject(
      builder, acoustic_items, /*begin_offset=*/264, /*end_offset=*/280,
      schema::AnySectionDataType_TFLiteModel);

  std::vector<flatbuffers::Offset<schema::SectionObject>> sections = {
      text2speech_meta_section, voice1_section, voice2_section,
      acoustic_section};
  auto section_metadata =
      schema::CreateSectionMetadata(builder, builder.CreateVector(sections));
  auto metadata = schema::CreateLiteRTLMMetaData(builder, 0, section_metadata);

  WriteDummyModelFile(test_file_path.string(), metadata, builder);

  {
    std::ofstream file(test_file_path.string(),
                       std::ios::binary | std::ios::app);
    std::string dummy(300, 'a');
    file.write(dummy.data(), dummy.size());
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryMappedFile> mapped_file,
                       MemoryMappedFile::Create(test_file_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader,
                       LitertLmLoader::Create(std::move(mapped_file)));

  ASSERT_TRUE(loader->GetText2SpeechMetadata().has_value());
  EXPECT_EQ(loader->GetText2SpeechMetadata()->Size(), 16);

  ASSERT_TRUE(loader->GetGenericBinaryData("af_heart").has_value());
  EXPECT_EQ(loader->GetGenericBinaryData("af_heart")->Size(), 16);

  ASSERT_TRUE(loader->GetGenericBinaryData("am_adam").has_value());
  EXPECT_EQ(loader->GetGenericBinaryData("am_adam")->Size(), 32);

  EXPECT_THAT(loader->GetGenericBinaryDataNames(),
              ::testing::UnorderedElementsAre("af_heart", "am_adam"));

  EXPECT_EQ(loader->GetTFLiteModel(proto::Text2SpeechMetadata::TF_LITE_ACOUSTIC)
                .Size(),
            16);
}

TEST(LitertLmLoaderTest, LoadCapabilityText2ImageMetadataAndSections) {
  auto test_file_path = std::filesystem::path(::testing::TempDir()) /
                        "text2image_capability_model.litertlm";

  flatbuffers::FlatBufferBuilder builder(1024);

  // Section 0: Text2ImageMetadataProto
  auto text2image_meta_section = schema::CreateSectionObject(
      builder, /*items=*/0, /*begin_offset=*/200, /*end_offset=*/216,
      schema::AnySectionDataType_Text2ImageMetadataProto);

  // Section 1: TFLiteModel with model_type = "tf_lite_image_denoiser"
  const std::string dit_model_type = "tf_lite_image_denoiser";
  auto dit_kv =
      schema::CreateKeyValuePair(builder, "model_type", dit_model_type);
  auto dit_items = builder.CreateVector(
      std::vector<flatbuffers::Offset<schema::KeyValuePair>>{dit_kv});
  auto dit_section = schema::CreateSectionObject(
      builder, dit_items, /*begin_offset=*/216, /*end_offset=*/240,
      schema::AnySectionDataType_TFLiteModel);

  // Section 2: TFLiteModel with model_type = "tf_lite_image_decoder"
  const std::string vae_model_type = "tf_lite_image_decoder";
  auto vae_kv =
      schema::CreateKeyValuePair(builder, "model_type", vae_model_type);
  auto vae_items = builder.CreateVector(
      std::vector<flatbuffers::Offset<schema::KeyValuePair>>{vae_kv});
  auto vae_section = schema::CreateSectionObject(
      builder, vae_items, /*begin_offset=*/240, /*end_offset=*/272,
      schema::AnySectionDataType_TFLiteModel);

  // Section 3: TFLiteModel with model_type =
  // "tf_lite_diffusion_transformer_initial" (Flux2Klein)
  const std::string dit_prep_model_type =
      "tf_lite_diffusion_transformer_initial";
  auto dit_prep_kv =
      schema::CreateKeyValuePair(builder, "model_type", dit_prep_model_type);
  auto dit_prep_items = builder.CreateVector(
      std::vector<flatbuffers::Offset<schema::KeyValuePair>>{dit_prep_kv});
  auto dit_prep_section = schema::CreateSectionObject(
      builder, dit_prep_items, /*begin_offset=*/272, /*end_offset=*/288,
      schema::AnySectionDataType_TFLiteModel);

  std::vector<flatbuffers::Offset<schema::SectionObject>> sections = {
      text2image_meta_section, dit_section, vae_section, dit_prep_section};
  auto section_metadata =
      schema::CreateSectionMetadata(builder, builder.CreateVector(sections));
  auto metadata = schema::CreateLiteRTLMMetaData(builder, 0, section_metadata);

  WriteDummyModelFile(test_file_path.string(), metadata, builder);

  {
    std::ofstream file(test_file_path.string(),
                       std::ios::binary | std::ios::app);
    std::string dummy(300, 'b');
    file.write(dummy.data(), dummy.size());
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryMappedFile> mapped_file,
                       MemoryMappedFile::Create(test_file_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader,
                       LitertLmLoader::Create(std::move(mapped_file)));

  ASSERT_TRUE(loader->GetText2ImageMetadata().has_value());
  EXPECT_EQ(loader->GetText2ImageMetadata()->Size(), 16);

  EXPECT_EQ(
      loader->GetTFLiteModel(proto::Text2ImageMetadata::TF_LITE_IMAGE_DENOISER)
          .Size(),
      24);
  EXPECT_EQ(
      loader->GetTFLiteModel(proto::Text2ImageMetadata::TF_LITE_IMAGE_DECODER)
          .Size(),
      32);
  EXPECT_EQ(
      loader
          ->GetTFLiteModel(
              proto::Text2ImageMetadata::TF_LITE_DIFFUSION_TRANSFORMER_INITIAL)
          .Size(),
      16);
}

TEST(LitertLmLoaderTest, LoadCapabilityAny2AnyMetadataAndSections) {
  auto test_file_path = std::filesystem::path(::testing::TempDir()) /
                        "any2any_capability_model.litertlm";

  flatbuffers::FlatBufferBuilder builder(1024);

  auto any2any_meta_section = schema::CreateSectionObject(
      builder, /*items=*/0, /*begin_offset=*/200, /*end_offset=*/216,
      schema::AnySectionDataType_Any2AnyMetadataProto);

  const std::string vision_model_type = "tf_lite_vision_encoder";
  auto vision_kv =
      schema::CreateKeyValuePair(builder, "model_type", vision_model_type);
  auto vision_items = builder.CreateVector(
      std::vector<flatbuffers::Offset<schema::KeyValuePair>>{vision_kv});
  auto vision_section = schema::CreateSectionObject(
      builder, vision_items, /*begin_offset=*/216, /*end_offset=*/240,
      schema::AnySectionDataType_TFLiteModel);

  const std::string vocoder_model_type = "tf_lite_audio_vocoder";
  auto vocoder_kv =
      schema::CreateKeyValuePair(builder, "model_type", vocoder_model_type);
  auto vocoder_items = builder.CreateVector(
      std::vector<flatbuffers::Offset<schema::KeyValuePair>>{vocoder_kv});
  auto vocoder_section = schema::CreateSectionObject(
      builder, vocoder_items, /*begin_offset=*/240, /*end_offset=*/272,
      schema::AnySectionDataType_TFLiteModel);

  std::vector<flatbuffers::Offset<schema::SectionObject>> sections = {
      any2any_meta_section, vision_section, vocoder_section};
  auto section_metadata =
      schema::CreateSectionMetadata(builder, builder.CreateVector(sections));
  auto metadata = schema::CreateLiteRTLMMetaData(builder, 0, section_metadata);

  WriteDummyModelFile(test_file_path.string(), metadata, builder);

  {
    std::ofstream file(test_file_path.string(),
                       std::ios::binary | std::ios::app);
    std::string dummy(300, 'c');
    file.write(dummy.data(), dummy.size());
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryMappedFile> mapped_file,
                       MemoryMappedFile::Create(test_file_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader,
                       LitertLmLoader::Create(std::move(mapped_file)));

  ASSERT_TRUE(loader->GetAny2AnyMetadata().has_value());
  EXPECT_EQ(loader->GetAny2AnyMetadata()->Size(), 16);

  EXPECT_EQ(
      loader->GetTFLiteModel(proto::Any2AnyMetadata::TF_LITE_VISION_ENCODER)
          .Size(),
      24);
  EXPECT_EQ(
      loader->GetTFLiteModel(proto::Any2AnyMetadata::TF_LITE_AUDIO_VOCODER)
          .Size(),
      32);
}

TEST(LitertLmLoaderTest, LoadCapabilityAny2AnyVisualGenSections) {
  auto test_file_path = std::filesystem::path(::testing::TempDir()) /
                        "any2any_visual_gen_model.litertlm";

  flatbuffers::FlatBufferBuilder builder(1024);

  auto any2any_meta_section = schema::CreateSectionObject(
      builder, /*items=*/0, /*begin_offset=*/256, /*end_offset=*/272,
      schema::AnySectionDataType_Any2AnyMetadataProto);

  const std::string vq_embedder_type = "tf_lite_vq_image_embedder";
  auto vq_embedder_kv =
      schema::CreateKeyValuePair(builder, "model_type", vq_embedder_type);
  auto vq_embedder_items = builder.CreateVector(
      std::vector<flatbuffers::Offset<schema::KeyValuePair>>{vq_embedder_kv});
  auto vq_embedder_section = schema::CreateSectionObject(
      builder, vq_embedder_items, /*begin_offset=*/272, /*end_offset=*/296,
      schema::AnySectionDataType_TFLiteModel);

  const std::string gen_head_type = "tf_lite_gen_head";
  auto gen_head_kv =
      schema::CreateKeyValuePair(builder, "model_type", gen_head_type);
  auto gen_head_items = builder.CreateVector(
      std::vector<flatbuffers::Offset<schema::KeyValuePair>>{gen_head_kv});
  auto gen_head_section = schema::CreateSectionObject(
      builder, gen_head_items, /*begin_offset=*/296, /*end_offset=*/328,
      schema::AnySectionDataType_TFLiteModel);

  const std::string vq_decoder_type = "tf_lite_vq_image_decoder";
  auto vq_decoder_kv =
      schema::CreateKeyValuePair(builder, "model_type", vq_decoder_type);
  auto vq_decoder_items = builder.CreateVector(
      std::vector<flatbuffers::Offset<schema::KeyValuePair>>{vq_decoder_kv});
  auto vq_decoder_section = schema::CreateSectionObject(
      builder, vq_decoder_items, /*begin_offset=*/328, /*end_offset=*/376,
      schema::AnySectionDataType_TFLiteModel);

  std::vector<flatbuffers::Offset<schema::SectionObject>> sections = {
      any2any_meta_section, vq_embedder_section, gen_head_section,
      vq_decoder_section};
  auto section_metadata =
      schema::CreateSectionMetadata(builder, builder.CreateVector(sections));
  auto metadata = schema::CreateLiteRTLMMetaData(builder, 0, section_metadata);

  WriteDummyModelFile(test_file_path.string(), metadata, builder);
  {
    std::ofstream file(test_file_path.string(),
                       std::ios::binary | std::ios::app);
    std::string dummy(400, 'v');
    file.write(dummy.data(), dummy.size());
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryMappedFile> mapped_file,
                       MemoryMappedFile::Create(test_file_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader,
                       LitertLmLoader::Create(std::move(mapped_file)));

  EXPECT_TRUE(loader->HasTFLiteModel(
      proto::Any2AnyMetadata::TF_LITE_VQ_IMAGE_EMBEDDER));
  EXPECT_TRUE(loader->HasTFLiteModel(proto::Any2AnyMetadata::TF_LITE_GEN_HEAD));
  EXPECT_TRUE(
      loader->HasTFLiteModel(proto::Any2AnyMetadata::TF_LITE_VQ_IMAGE_DECODER));
  EXPECT_EQ(
      loader->GetTFLiteModel(proto::Any2AnyMetadata::TF_LITE_VQ_IMAGE_EMBEDDER)
          .Size(),
      24);
  EXPECT_EQ(
      loader->GetTFLiteModel(proto::Any2AnyMetadata::TF_LITE_GEN_HEAD).Size(),
      32);
  EXPECT_EQ(
      loader->GetTFLiteModel(proto::Any2AnyMetadata::TF_LITE_VQ_IMAGE_DECODER)
          .Size(),
      48);
}

TEST(LitertLmLoaderTest, RejectsUnknownArbitraryModelTypeWireString) {
  auto test_file_path = std::filesystem::path(::testing::TempDir()) /
                        "unknown_model_type.litertlm";

  flatbuffers::FlatBufferBuilder builder(1024);
  const std::string custom_type = "tf_lite_custom_subgraph";
  auto kv = schema::CreateKeyValuePair(builder, "model_type", custom_type);
  auto items = builder.CreateVector(
      std::vector<flatbuffers::Offset<schema::KeyValuePair>>{kv});
  auto section = schema::CreateSectionObject(
      builder, items, /*begin_offset=*/200, /*end_offset=*/216,
      schema::AnySectionDataType_TFLiteModel);
  auto section_metadata = schema::CreateSectionMetadata(
      builder,
      builder.CreateVector(
          std::vector<flatbuffers::Offset<schema::SectionObject>>{section}));
  auto metadata = schema::CreateLiteRTLMMetaData(builder, 0, section_metadata);

  WriteDummyModelFile(test_file_path.string(), metadata, builder);
  {
    std::ofstream file(test_file_path.string(),
                       std::ios::binary | std::ios::app);
    std::string dummy(256, 'x');
    file.write(dummy.data(), dummy.size());
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryMappedFile> mapped_file,
                       MemoryMappedFile::Create(test_file_path.string()));
  EXPECT_THAT(LitertLmLoader::Create(std::move(mapped_file)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       ::testing::HasSubstr("Unknown model type")));
}

TEST(LitertLmLoaderTest, RoundTripsCustomModelAnyInOmniMetadataSections) {
  // Verify both packed known protos and opaque unregistered custom type URLs
  // survive serialization into a .litertlm container and loading via
  // LitertLmLoader.
  proto::Any2AnyMetadata any2any_in;
  proto::MiniCpmO packed_payload;
  packed_payload.set_llm_hidden_size(2048);
  ASSERT_TRUE(
      any2any_in.mutable_any2any_model_type()->mutable_custom_model()->PackFrom(
          packed_payload));
  const std::string any2any_bytes = any2any_in.SerializeAsString();

  proto::Speech2TextMetadata s2t_in;
  auto* s2t_custom = s2t_in.mutable_asr_model_type()->mutable_custom_model();
  s2t_custom->set_type_url("type.googleapis.com/example.custom.CustomAsr");
  const std::string opaque_payload =
      "\x08\x2a\x12\x03"
      "abc";
  s2t_custom->set_value(opaque_payload);
  const std::string s2t_bytes = s2t_in.SerializeAsString();

  auto build_header = [&](uint64_t base_offset,
                          flatbuffers::FlatBufferBuilder& b) {
    auto s1 = schema::CreateSectionObject(
        b, /*items=*/0, base_offset, base_offset + any2any_bytes.size(),
        schema::AnySectionDataType_Any2AnyMetadataProto);
    auto s2 = schema::CreateSectionObject(
        b, /*items=*/0, base_offset + any2any_bytes.size(),
        base_offset + any2any_bytes.size() + s2t_bytes.size(),
        schema::AnySectionDataType_Speech2TextMetadataProto);
    auto sections = b.CreateVector(
        std::vector<flatbuffers::Offset<schema::SectionObject>>{s1, s2});
    auto section_metadata = schema::CreateSectionMetadata(b, sections);
    auto metadata = schema::CreateLiteRTLMMetaData(b, 0, section_metadata);
    b.Finish(metadata);
  };

  flatbuffers::FlatBufferBuilder size_probe(512);
  build_header(/*base_offset=*/1, size_probe);
  const uint64_t header_end = 32 + size_probe.GetSize();

  flatbuffers::FlatBufferBuilder builder(512);
  build_header(header_end, builder);
  ASSERT_EQ(32 + builder.GetSize(), header_end);

  auto test_file_path = std::filesystem::path(::testing::TempDir()) /
                        "omni_custom_model_any.litertlm";
  WriteDummyModelFile(test_file_path.string(), builder);
  {
    std::ofstream file(test_file_path.string(),
                       std::ios::binary | std::ios::app);
    file.write(any2any_bytes.data(), any2any_bytes.size());
    file.write(s2t_bytes.data(), s2t_bytes.size());
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryMappedFile> mapped_file,
                       MemoryMappedFile::Create(test_file_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader,
                       LitertLmLoader::Create(std::move(mapped_file)));

  auto any2any_buf = loader->GetAny2AnyMetadata();
  ASSERT_TRUE(any2any_buf.has_value());
  proto::Any2AnyMetadata any2any_out;
  ASSERT_TRUE(
      any2any_out.ParseFromArray(any2any_buf->Data(), any2any_buf->Size()));
  ASSERT_TRUE(any2any_out.any2any_model_type().has_custom_model());
  proto::MiniCpmO unpacked;
  ASSERT_TRUE(
      any2any_out.any2any_model_type().custom_model().UnpackTo(&unpacked));
  EXPECT_EQ(unpacked.llm_hidden_size(), 2048);

  auto s2t_buf = loader->GetSpeech2TextMetadata();
  ASSERT_TRUE(s2t_buf.has_value());
  proto::Speech2TextMetadata s2t_out;
  ASSERT_TRUE(s2t_out.ParseFromArray(s2t_buf->Data(), s2t_buf->Size()));
  ASSERT_TRUE(s2t_out.asr_model_type().has_custom_model());
  const auto& custom_s2t = s2t_out.asr_model_type().custom_model();
  EXPECT_EQ(absl::string_view(custom_s2t.type_url()),
            "type.googleapis.com/example.custom.CustomAsr");
  EXPECT_EQ(std::string(custom_s2t.value()), opaque_payload);
}

TEST(LitertLmLoaderTest, IgnoresNonStringSectionItemValues) {
  auto test_file_path = std::filesystem::path(::testing::TempDir()) /
                        "non_string_section_items.litertlm";

  flatbuffers::FlatBufferBuilder builder(1024);
  auto model_type_key = builder.CreateString("model_type");
  auto model_type_val = schema::CreateInt32(builder, 0);
  auto non_string_model_type = schema::CreateKeyValuePair(
      builder, model_type_key, schema::VData_Int32, model_type_val.Union());

  auto backend_key = builder.CreateString("backend_constraint");
  auto backend_val = schema::CreateInt32(builder, 1);
  auto non_string_backend_constraint = schema::CreateKeyValuePair(
      builder, backend_key, schema::VData_Int32, backend_val.Union());

  auto activation_key = builder.CreateString("prefer_activation_type");
  auto activation_val = schema::CreateInt32(builder, 2);
  auto non_string_prefer_activation_type = schema::CreateKeyValuePair(
      builder, activation_key, schema::VData_Int32, activation_val.Union());

  std::vector<flatbuffers::Offset<schema::KeyValuePair>> item_offsets = {
      non_string_model_type, non_string_backend_constraint,
      non_string_prefer_activation_type};
  auto items = builder.CreateVector(item_offsets);
  auto section = schema::CreateSectionObject(
      builder, items, /*begin_offset=*/512, /*end_offset=*/528,
      schema::AnySectionDataType_TFLiteModel);
  std::vector<flatbuffers::Offset<schema::SectionObject>> section_offsets = {
      section};
  auto section_metadata = schema::CreateSectionMetadata(
      builder, builder.CreateVector(section_offsets));
  auto metadata = schema::CreateLiteRTLMMetaData(builder, 0, section_metadata);

  WriteDummyModelFile(test_file_path.string(), metadata, builder);
  {
    std::ofstream file(test_file_path.string(),
                       std::ios::binary | std::ios::app);
    std::string dummy(600, 'x');
    file.write(dummy.data(), dummy.size());
  }

  ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryMappedFile> mapped_file,
                       MemoryMappedFile::Create(test_file_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader,
                       LitertLmLoader::Create(std::move(mapped_file)));

  EXPECT_TRUE(
      loader->HasTFLiteModel(proto::LlmMetadata::TF_LITE_PREFILL_DECODE));
  EXPECT_FALSE(loader
                   ->GetTFLiteModelBackendConstraint(
                       proto::LlmMetadata::TF_LITE_PREFILL_DECODE)
                   .has_value());
  EXPECT_FALSE(loader
                   ->GetTFLiteModelPreferActivationType(
                       proto::LlmMetadata::TF_LITE_PREFILL_DECODE)
                   .has_value());
}

TEST(LitertLmLoaderTest,
     ScopedSectionBufferMapsTransientlyWithoutCachingAndRemapsOnDemand) {
  auto test_file_path =
      std::filesystem::path(::testing::TempDir()) / "scoped_section.litertlm";

  flatbuffers::FlatBufferBuilder builder(1024);
  const std::string payload = "litert-lm-metadata-payload";
  const uint64_t begin_offset = 512;
  const uint64_t end_offset = begin_offset + payload.size();
  auto section_object =
      schema::CreateSectionObject(builder, 0, begin_offset, end_offset,
                                  schema::AnySectionDataType_LlmMetadataProto);
  std::vector<flatbuffers::Offset<schema::SectionObject>> section_offsets = {
      section_object};
  auto section_metadata = schema::CreateSectionMetadata(
      builder, builder.CreateVector(section_offsets));
  auto metadata = schema::CreateLiteRTLMMetaData(builder, 0, section_metadata);
  WriteDummyModelFile(test_file_path.string(), metadata, builder);
  {
    std::fstream file(test_file_path.string(),
                      std::ios::binary | std::ios::in | std::ios::out);
    file.seekp(static_cast<std::streamoff>(begin_offset));
    file.write(payload.data(), static_cast<std::streamsize>(payload.size()));
  }

  const BufferKey key(schema::AnySectionDataType_LlmMetadataProto);

  // ScopedFile-backed loader: each scoped handle owns a transient mmap that is
  // unmapped on destruction and is never cached in the loader.
  {
    ASSERT_OK_AND_ASSIGN(ScopedFile model_file,
                         ScopedFile::Open(test_file_path.string()));
    ASSERT_OK_AND_ASSIGN(auto loader,
                         LitertLmLoader::Create(std::move(model_file)));

    {
      ASSERT_OK_AND_ASSIGN(auto first_buf, loader->GetScopedSectionBuffer(key));
      EXPECT_TRUE(first_buf.OwnsMapping());
      ASSERT_EQ(first_buf.Buffer().Size(), payload.size());
      EXPECT_EQ(std::memcmp(first_buf.Buffer().Data(), payload.data(),
                            payload.size()),
                0);
      EXPECT_FALSE(loader->IsSectionMappedForTesting(key));
    }
    EXPECT_FALSE(loader->IsSectionMappedForTesting(key));

    // Repeat load after the first handle was destroyed and unmapped.
    {
      ASSERT_OK_AND_ASSIGN(auto second_buf,
                           loader->GetScopedSectionBuffer(key));
      EXPECT_TRUE(second_buf.OwnsMapping());
      ASSERT_EQ(second_buf.Buffer().Size(), payload.size());
      EXPECT_EQ(std::memcmp(second_buf.Buffer().Data(), payload.data(),
                            payload.size()),
                0);
      EXPECT_FALSE(loader->IsSectionMappedForTesting(key));
    }

    // Cached GetSectionBuffer() stays mapped and valid even after a scoped
    // handle for the same key is created and destroyed.
    ASSERT_OK_AND_ASSIGN(auto cached_buf, loader->GetSectionBuffer(key));
    EXPECT_TRUE(loader->IsSectionMappedForTesting(key));
    {
      ASSERT_OK_AND_ASSIGN(auto scoped_buf,
                           loader->GetScopedSectionBuffer(key));
      EXPECT_TRUE(scoped_buf.OwnsMapping());
      EXPECT_EQ(std::memcmp(scoped_buf.Buffer().Data(), payload.data(),
                            payload.size()),
                0);
    }
    EXPECT_TRUE(loader->IsSectionMappedForTesting(key));
    EXPECT_EQ(std::memcmp(cached_buf.Data(), payload.data(), payload.size()),
              0);
  }

  // MemoryMappedFile-backed loader: scoped handles view the shared mapping
  // without creating an extra mmap.
  {
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<MemoryMappedFile> mapped_file,
                         MemoryMappedFile::Create(test_file_path.string()));
    ASSERT_OK_AND_ASSIGN(auto loader,
                         LitertLmLoader::Create(std::move(mapped_file)));
    for (int i = 0; i < 2; ++i) {
      ASSERT_OK_AND_ASSIGN(auto scoped_buf,
                           loader->GetScopedSectionBuffer(key));
      EXPECT_FALSE(scoped_buf.OwnsMapping());
      ASSERT_EQ(scoped_buf.Buffer().Size(), payload.size());
      EXPECT_EQ(std::memcmp(scoped_buf.Buffer().Data(), payload.data(),
                            payload.size()),
                0);
      EXPECT_FALSE(loader->IsSectionMappedForTesting(key));
    }
  }
}

TEST(LitertLmLoaderTest,
     GetScopedSentencePieceTokenizerDoesNotRetainSectionMapping) {
  const auto model_path = std::filesystem::path(::testing::SrcDir()) /
                          "litert_lm/runtime/testdata/test_lm.litertlm";
  ASSERT_OK_AND_ASSIGN(auto model_file, ScopedFile::Open(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader,
                       LitertLmLoader::Create(std::move(model_file)));

  const BufferKey bare_key(schema::AnySectionDataType_SP_Tokenizer);
  const BufferKey prefill_key(schema::AnySectionDataType_SP_Tokenizer,
                              "tf_lite_prefill_decode");

  std::string first_bytes;
  {
    auto first = loader->GetScopedSentencePieceTokenizer();
    ASSERT_TRUE(first.has_value());
    EXPECT_TRUE(first->OwnsMapping());
    ASSERT_GT(first->Buffer().Size(), 0);
    first_bytes.assign(first->Buffer().StrView());
    EXPECT_FALSE(loader->IsSectionMappedForTesting(bare_key));
    EXPECT_FALSE(loader->IsSectionMappedForTesting(prefill_key));
  }

  // Repeat load after destruction remaps cleanly and returns identical bytes.
  {
    auto second = loader->GetScopedSentencePieceTokenizer();
    ASSERT_TRUE(second.has_value());
    EXPECT_TRUE(second->OwnsMapping());
    EXPECT_EQ(second->Buffer().StrView(), first_bytes);
    EXPECT_FALSE(loader->IsSectionMappedForTesting(bare_key));
    EXPECT_FALSE(loader->IsSectionMappedForTesting(prefill_key));
  }
}

TEST(LitertLmLoaderTest, GetHuggingFaceTokenizerDoesNotRetainSectionMapping) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_hf_tokenizer.litertlm";
  ASSERT_OK_AND_ASSIGN(auto model_file, ScopedFile::Open(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto loader,
                       LitertLmLoader::Create(std::move(model_file)));

  const BufferKey bare_key(schema::AnySectionDataType_HF_Tokenizer_Zlib);
  const BufferKey prefill_key(schema::AnySectionDataType_HF_Tokenizer_Zlib,
                              "tf_lite_prefill_decode");

  auto first = loader->GetHuggingFaceTokenizer();
  ASSERT_TRUE(first.has_value());
  ASSERT_GT(first->Size(), 0);
  EXPECT_FALSE(loader->IsSectionMappedForTesting(bare_key));
  EXPECT_FALSE(loader->IsSectionMappedForTesting(prefill_key));

  // Repeat load after the compressed section was unmapped.
  auto second = loader->GetHuggingFaceTokenizer();
  ASSERT_TRUE(second.has_value());
  EXPECT_EQ(second->StrView(), first->StrView());
  EXPECT_FALSE(loader->IsSectionMappedForTesting(bare_key));
  EXPECT_FALSE(loader->IsSectionMappedForTesting(prefill_key));
}

TEST(LitertLmLoaderTest, ConcurrentTokenizerLoadsAreThreadSafe) {
  constexpr int kNumThreads = 8;
  constexpr int kIterations = 25;

  // SentencePiece: concurrent scoped loads + cached loads must never race or
  // unmap another thread's mapping.
  {
    const auto model_path = std::filesystem::path(::testing::SrcDir()) /
                            "litert_lm/runtime/testdata/test_lm.litertlm";
    ASSERT_OK_AND_ASSIGN(auto model_file,
                         ScopedFile::Open(model_path.string()));
    ASSERT_OK_AND_ASSIGN(auto loader,
                         LitertLmLoader::Create(std::move(model_file)));

    auto reference = loader->GetScopedSentencePieceTokenizer();
    ASSERT_TRUE(reference.has_value());
    const std::string expected(reference->Buffer().StrView());
    reference.reset();

    std::vector<std::thread> threads;
    threads.reserve(kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
      threads.emplace_back([&, t]() {
        for (int i = 0; i < kIterations; ++i) {
          if (t == 0 && (i % 5 == 0)) {
            auto cached = loader->GetSentencePieceTokenizer();
            ASSERT_TRUE(cached.has_value());
            EXPECT_EQ(cached->StrView(), expected);
          } else {
            auto scoped = loader->GetScopedSentencePieceTokenizer();
            ASSERT_TRUE(scoped.has_value());
            EXPECT_EQ(scoped->Buffer().StrView(), expected);
          }
        }
      });
    }
    for (auto& thread : threads) {
      thread.join();
    }
  }

  // HuggingFace: concurrent decompression + transient unmap must be safe.
  {
    const auto model_path =
        std::filesystem::path(::testing::SrcDir()) /
        "litert_lm/runtime/testdata/test_hf_tokenizer.litertlm";
    ASSERT_OK_AND_ASSIGN(auto model_file,
                         ScopedFile::Open(model_path.string()));
    ASSERT_OK_AND_ASSIGN(auto loader,
                         LitertLmLoader::Create(std::move(model_file)));

    auto reference = loader->GetHuggingFaceTokenizer();
    ASSERT_TRUE(reference.has_value());
    const std::string expected(reference->StrView());

    std::vector<std::thread> threads;
    threads.reserve(kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
      threads.emplace_back([&]() {
        for (int i = 0; i < kIterations; ++i) {
          auto tok = loader->GetHuggingFaceTokenizer();
          ASSERT_TRUE(tok.has_value());
          EXPECT_EQ(tok->StrView(), expected);
        }
      });
    }
    for (auto& thread : threads) {
      thread.join();
    }
    EXPECT_FALSE(loader->IsSectionMappedForTesting(
        BufferKey(schema::AnySectionDataType_HF_Tokenizer_Zlib)));
    EXPECT_FALSE(loader->IsSectionMappedForTesting(BufferKey(
        schema::AnySectionDataType_HF_Tokenizer_Zlib, "tf_lite_prefill_decode")));
  }
}

}  // namespace
}  // namespace litert::lm
