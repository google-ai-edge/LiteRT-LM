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
#include <cstring>
#include <filesystem>  // NOLINT: Required for resize_file().
#include <fstream>
#include <ios>
#include <optional>
#include <sstream>
#include <string>
#include <system_error>  // NOLINT: Required for std::error_code.
#include <tuple>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "flatbuffers/buffer.h"  // from @flatbuffers
#include "flatbuffers/flatbuffer_builder.h"  // from @flatbuffers
#include "flatbuffers/flexbuffers.h"  // from @flatbuffers
#include "third_party/gloop/util/gtl/c_memcpy.h"
#include "runtime/proto/embedding_metadata.pb.h"
#include "runtime/proto/embedding_model_type.pb.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/llm_model_type.pb.h"
#include "schema/core/litertlm_header.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"  // from @litert
#include "tflite/version.h"  // from @litert

namespace litert::lm::schema::model_info {
namespace {

using ::absl_testing::StatusIs;

// Helper to create a minimal TFLite model in memory with signatures of
// specified token lengths.
std::string CreateMinimalTFLiteModel(const std::vector<int>& token_lengths) {
  flatbuffers::FlatBufferBuilder builder;

  std::vector<flatbuffers::Offset<tflite::SignatureDef>> signature_defs;
  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  std::vector<flatbuffers::Offset<tflite::Tensor>> tensors;

  // We need to create a subgraph with tensors for the signatures to point to.
  // We will create one output tensor for each signature.
  for (size_t i = 0; i < token_lengths.size(); ++i) {
    int length = token_lengths[i];
    std::vector<int32_t> shape_dims = {1, length, 2048};
    auto shape_offset = builder.CreateVector(shape_dims);

    auto tensor_offset = tflite::CreateTensor(
        builder, shape_offset, tflite::TensorType_FLOAT32, /*buffer=*/0,
        builder.CreateString(absl::StrCat("features_", i)));
    tensors.push_back(tensor_offset);
  }

  // Create subgraph with the tensors.
  auto subgraph_offset = tflite::CreateSubGraph(
      builder, builder.CreateVector(tensors), /*inputs=*/0, /*outputs=*/0);
  subgraphs.push_back(subgraph_offset);

  // Create signatures pointing to the tensors in the subgraph.
  for (size_t i = 0; i < token_lengths.size(); ++i) {
    std::vector<flatbuffers::Offset<tflite::TensorMap>> outputs;
    outputs.push_back(tflite::CreateTensorMap(
        builder, builder.CreateString("features"), /*tensor_index=*/i));

    auto signature_offset = tflite::CreateSignatureDef(
        builder, /*inputs=*/0, builder.CreateVector(outputs),
        builder.CreateString(absl::StrCat("vision_sig_", i)),
        /*subgraph_index=*/0);
    signature_defs.push_back(signature_offset);
  }

  // Create the model.
  auto model_offset = tflite::CreateModel(
      builder, TFLITE_SCHEMA_VERSION, /*operator_codes=*/0,
      builder.CreateVector(subgraphs), /*description=*/0, /*buffers=*/0,
      /*metadata_buffer=*/0, /*metadata=*/0,
      builder.CreateVector(signature_defs));

  tflite::FinishModelBuffer(builder, model_offset);
  return std::string(reinterpret_cast<const char*>(builder.GetBufferPointer()),
                     builder.GetSize());
}

// Helper to create a minimal embedding encoder TFLite model in memory with
// signature defs specifying input sequence lengths and output embedding
// dimension.
std::string CreateMinimalEmbeddingTFLiteModel(
    int embedding_dim, const std::vector<int>& input_lengths) {
  flatbuffers::FlatBufferBuilder builder;

  std::vector<flatbuffers::Offset<tflite::SignatureDef>> signature_defs;
  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs;
  std::vector<flatbuffers::Offset<tflite::Tensor>> tensors;

  for (size_t i = 0; i < input_lengths.size(); ++i) {
    int length = input_lengths[i];
    std::vector<int32_t> in_shape = {1, length};
    auto in_shape_offset = builder.CreateVector(in_shape);
    auto in_tensor = tflite::CreateTensor(
        builder, in_shape_offset, tflite::TensorType_INT32, /*buffer=*/0,
        builder.CreateString(absl::StrCat("tokens_", i)));
    tensors.push_back(in_tensor);

    std::vector<int32_t> out_shape = {1, embedding_dim};
    auto out_shape_offset = builder.CreateVector(out_shape);
    auto out_tensor = tflite::CreateTensor(
        builder, out_shape_offset, tflite::TensorType_FLOAT32, /*buffer=*/0,
        builder.CreateString(absl::StrCat("embeddings_", i)));
    tensors.push_back(out_tensor);
  }

  auto subgraph_offset = tflite::CreateSubGraph(
      builder, builder.CreateVector(tensors), /*inputs=*/0, /*outputs=*/0);
  subgraphs.push_back(subgraph_offset);

  for (size_t i = 0; i < input_lengths.size(); ++i) {
    std::vector<flatbuffers::Offset<tflite::TensorMap>> inputs;
    inputs.push_back(tflite::CreateTensorMap(
        builder, builder.CreateString("tokens"), /*tensor_index=*/2 * i));

    std::vector<flatbuffers::Offset<tflite::TensorMap>> outputs;
    outputs.push_back(tflite::CreateTensorMap(
        builder, builder.CreateString("embeddings"),
        /*tensor_index=*/2 * i + 1));

    auto signature_offset = tflite::CreateSignatureDef(
        builder, builder.CreateVector(inputs), builder.CreateVector(outputs),
        builder.CreateString(absl::StrCat("encoder_", input_lengths[i])),
        /*subgraph_index=*/0);
    signature_defs.push_back(signature_offset);
  }

  auto model_offset = tflite::CreateModel(
      builder, TFLITE_SCHEMA_VERSION, /*operator_codes=*/0,
      builder.CreateVector(subgraphs), /*description=*/0, /*buffers=*/0,
      /*metadata_buffer=*/0, /*metadata=*/0,
      builder.CreateVector(signature_defs));

  tflite::FinishModelBuffer(builder, model_offset);
  return std::string(reinterpret_cast<const char*>(builder.GetBufferPointer()),
                     builder.GetSize());
}

struct TestInputSpec {
  std::string name;
  std::vector<int32_t> shape;
  // Empty for static shapes; holds -1 for dynamic dimensions otherwise.
  std::vector<int32_t> shape_signature = {};
};

struct TestSignatureSpec {
  std::string key;
  std::vector<TestInputSpec> inputs;
};

// Helper to create a minimal LLM TFLite model in memory whose signatures (all
// in one subgraph) have the given input tensors.
std::string CreateLlmTFLiteModel(
    const std::vector<TestSignatureSpec>& signatures) {
  flatbuffers::FlatBufferBuilder builder;

  std::vector<flatbuffers::Offset<tflite::Tensor>> tensors;
  for (const auto& signature : signatures) {
    for (const auto& input : signature.inputs) {
      tensors.push_back(tflite::CreateTensorDirect(
          builder, &input.shape, tflite::TensorType_FLOAT32, /*buffer=*/0,
          input.name.c_str(), /*quantization=*/0, /*is_variable=*/false,
          /*sparsity=*/0,
          input.shape_signature.empty() ? nullptr : &input.shape_signature));
    }
  }
  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs = {
      tflite::CreateSubGraph(builder, builder.CreateVector(tensors),
                             /*inputs=*/0, /*outputs=*/0)};

  std::vector<flatbuffers::Offset<tflite::SignatureDef>> signature_defs;
  uint32_t tensor_index = 0;
  for (const auto& signature : signatures) {
    std::vector<flatbuffers::Offset<tflite::TensorMap>> inputs;
    for (const auto& input : signature.inputs) {
      inputs.push_back(tflite::CreateTensorMap(
          builder, builder.CreateString(input.name), tensor_index++));
    }
    signature_defs.push_back(tflite::CreateSignatureDef(
        builder, builder.CreateVector(inputs), /*outputs=*/0,
        builder.CreateString(signature.key), /*subgraph_index=*/0));
  }

  auto model_offset = tflite::CreateModel(
      builder, TFLITE_SCHEMA_VERSION, /*operator_codes=*/0,
      builder.CreateVector(subgraphs), /*description=*/0, /*buffers=*/0,
      /*metadata_buffer=*/0, /*metadata=*/0,
      builder.CreateVector(signature_defs));

  tflite::FinishModelBuffer(builder, model_offset);
  return std::string(reinterpret_cast<const char*>(builder.GetBufferPointer()),
                     builder.GetSize());
}

// Helper to create a minimal LLM TFLite model in memory with a prefill
// signature whose attention mask input has `context_length` as its last
// dimension.
std::string CreateMinimalPrefillTFLiteModel(int context_length) {
  return CreateLlmTFLiteModel(
      {{"prefill_128", {{"mask", {1, 1, 128, context_length}}}}});
}

struct TFLiteSectionConfig {
  std::string model_type;
  std::string backend_constraint = "";
  std::string soc_name = "";
  std::string payload = "";
  // Section size, if larger than `payload`, which then holds its leading bytes.
  // The returned data ends with `payload`, so only the last section may set
  // this, and a file written from the data must be extended to the section's
  // end.
  uint64_t size = 0;
  std::vector<std::pair<std::string, bool>> extra_bool_items = {};
  std::vector<std::pair<std::string, std::string>> extra_string_items = {};
};

std::string CreateTestLiteRTLMWithConfigs(
    const std::string& model_class, const std::string& tf_hub_model_id,
    const std::vector<TFLiteSectionConfig>& section_configs,
    const proto::LlmMetadata* llm_metadata_proto = nullptr,
    const std::vector<std::pair<std::string, std::string>>&
        extra_system_entries = {},
    const proto::EmbeddingMetadata* embedding_metadata_proto = nullptr) {
  flatbuffers::FlatBufferBuilder builder;

  // 1. System Metadata
  std::vector<flatbuffers::Offset<KeyValuePair>> system_entries;
  if (!model_class.empty()) {
    system_entries.push_back(
        CreateKeyValuePair(builder, "model_class", model_class));
  }
  if (!tf_hub_model_id.empty()) {
    system_entries.push_back(
        CreateKeyValuePair(builder, "tf_hub_model_id", tf_hub_model_id));
  }
  for (const auto& entry : extra_system_entries) {
    system_entries.push_back(
        CreateKeyValuePair(builder, entry.first, entry.second));
  }
  flatbuffers::Offset<SystemMetadata> system_metadata = 0;
  if (!system_entries.empty()) {
    system_metadata =
        CreateSystemMetadata(builder, builder.CreateVector(system_entries));
  }

  // 2. Sections
  std::vector<flatbuffers::Offset<SectionObject>> section_objects;
  uint64_t current_offset = 16384;  // Simulated block boundary

  std::string serialized_llm_proto;
  if (llm_metadata_proto != nullptr) {
    serialized_llm_proto = llm_metadata_proto->SerializeAsString();
    uint64_t proto_begin = current_offset;
    uint64_t proto_end = proto_begin + serialized_llm_proto.size();
    current_offset = proto_end;

    section_objects.push_back(
        CreateSectionObject(builder, 0, proto_begin, proto_end,
                            AnySectionDataType_LlmMetadataProto));
  }

  std::string serialized_embedding_proto;
  if (embedding_metadata_proto != nullptr) {
    serialized_embedding_proto =
        embedding_metadata_proto->SerializeAsString();
    uint64_t proto_begin = current_offset;
    uint64_t proto_end = proto_begin + serialized_embedding_proto.size();
    current_offset = proto_end;

    section_objects.push_back(
        CreateSectionObject(builder, 0, proto_begin, proto_end,
                            AnySectionDataType_EmbeddingMetadataProto));
  }

  std::vector<std::string> payloads;
  for (const auto& config : section_configs) {
    std::vector<flatbuffers::Offset<KeyValuePair>> items;
    items.push_back(
        CreateKeyValuePair(builder, "model_type", config.model_type));
    if (!config.backend_constraint.empty()) {
      items.push_back(CreateKeyValuePair(builder, "backend_constraint",
                                         config.backend_constraint));
    }
    if (!config.soc_name.empty()) {
      items.push_back(CreateKeyValuePair(builder, "soc_name", config.soc_name));
    }
    for (const auto& [key, val] : config.extra_bool_items) {
      items.push_back(CreateKeyValuePair(builder, key, val));
    }
    for (const auto& [key, val] : config.extra_string_items) {
      items.push_back(CreateKeyValuePair(builder, key, val));
    }

    std::string payload = config.payload;
    if (payload.empty()) {
      if (config.model_type == "tf_lite_vision_adapter" ||
          config.model_type == "tf_lite_vision_encoder") {
        payload = CreateMinimalTFLiteModel({280});
      } else {
        payload = std::string(100, '\0');
      }
    }
    payloads.push_back(payload);

    uint64_t model_begin = current_offset;
    uint64_t model_end =
        model_begin + std::max<uint64_t>(payload.size(), config.size);
    current_offset = model_end;

    section_objects.push_back(
        CreateSectionObject(builder, builder.CreateVector(items), model_begin,
                            model_end, AnySectionDataType_TFLiteModel));
  }

  flatbuffers::Offset<SectionMetadata> section_metadata = 0;
  if (!section_objects.empty()) {
    section_metadata =
        CreateSectionMetadata(builder, builder.CreateVector(section_objects));
  }

  auto root =
      CreateLiteRTLMMetaData(builder, system_metadata, section_metadata);
  builder.Finish(root);

  size_t flatbuffer_size = builder.GetSize();
  std::ostringstream output_stream(std::ios::binary);

  // Magic & versions
  output_stream.write("LITERTLM", 8);
  output_stream.write(reinterpret_cast<const char*>(&LITERTLM_MAJOR_VERSION),
                      sizeof(uint32_t));
  output_stream.write(reinterpret_cast<const char*>(&LITERTLM_MINOR_VERSION),
                      sizeof(uint32_t));
  output_stream.write(reinterpret_cast<const char*>(&LITERTLM_PATCH_VERSION),
                      sizeof(uint32_t));

  // Padding
  uint32_t padding = 0;
  output_stream.write(reinterpret_cast<const char*>(&padding),
                      sizeof(uint32_t));

  // Header end offset
  uint64_t header_end_offset = 32 + flatbuffer_size;
  output_stream.write(reinterpret_cast<const char*>(&header_end_offset),
                      sizeof(uint64_t));

  // Flatbuffer
  output_stream.write(reinterpret_cast<const char*>(builder.GetBufferPointer()),
                      flatbuffer_size);

  // Fill up to 16384 with padding if needed
  std::string header_data = output_stream.str();
  if (header_data.size() < 16384) {
    header_data.resize(16384, '\0');
  }

  // Append serialized proto
  header_data.append(serialized_llm_proto);
  header_data.append(serialized_embedding_proto);

  // Append payloads
  for (const auto& p : payloads) {
    header_data.append(p);
  }

  return header_data;
}

// Helper to create a LiteRT-LM file structure in memory with optional model
// payloads.
std::string CreateTestLiteRTLM(
    const std::string& model_class, const std::string& tf_hub_model_id,
    const std::vector<std::string>& tflite_model_types,
    const proto::LlmMetadata* llm_metadata_proto = nullptr,
    const std::vector<std::string>& model_payloads = {}) {
  std::vector<TFLiteSectionConfig> configs;
  for (size_t i = 0; i < tflite_model_types.size(); ++i) {
    TFLiteSectionConfig cfg;
    cfg.model_type = tflite_model_types[i];
    if (i < model_payloads.size()) {
      cfg.payload = model_payloads[i];
    }
    configs.push_back(cfg);
  }
  return CreateTestLiteRTLMWithConfigs(model_class, tf_hub_model_id, configs,
                                       llm_metadata_proto);
}

// Tests that the parser successfully extracts explicit capabilities and
// metadata when the LlmMetadata proto is fully populated.
TEST(ModelInfoFileTest, GetModelInfo_ExtractsSystemMetadataAndLlmCapabilities) {
  proto::LlmMetadata proto_meta;
  proto_meta.set_supports_thinking(true);
  proto_meta.set_supports_function_calling(true);
  auto* sp = proto_meta.mutable_sampler_params();
  sp->set_type(proto::SamplerParameters::TOP_P);
  sp->set_k(10);
  sp->set_p(0.95f);
  sp->set_temperature(0.7f);

  std::string file_data =
      CreateTestLiteRTLM("IT", "google/gemma-3-1b-it",
                         {"tf_lite_vision_encoder", "tf_lite_mtp_drafter",
                          "tf_lite_video_encoder"},
                         &proto_meta);

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  const auto& llm = *result.llm_capability;
  EXPECT_EQ(llm.supports_function_calling, true);
  EXPECT_EQ(llm.supports_thinking, true);
  EXPECT_TRUE(llm.supports_speculative_decoding);

  // Check default sampler parameters
  EXPECT_EQ(llm.default_sampler_params.type, SamplerType::kTopP);
  EXPECT_EQ(llm.default_sampler_params.k, 10);
  EXPECT_FLOAT_EQ(llm.default_sampler_params.p, 0.95f);
  EXPECT_FLOAT_EQ(llm.default_sampler_params.temperature, 0.7f);

  // Check modalities (Text, Vision, Video)
  EXPECT_TRUE(llm.input_modalities.text);
  EXPECT_TRUE(llm.input_modalities.vision);
  EXPECT_FALSE(llm.input_modalities.audio);
  EXPECT_TRUE(llm.input_modalities.video);

  EXPECT_TRUE(llm.output_modalities.text);
  EXPECT_FALSE(llm.output_modalities.vision);
  EXPECT_FALSE(llm.output_modalities.audio);
  EXPECT_FALSE(llm.output_modalities.video);
}

TEST(ModelInfoFileTest, GetModelInfo_ExtractsMaxVisionTokenBudget) {
  proto::LlmMetadata proto_meta;
  auto* model_type = proto_meta.mutable_llm_model_type();
  auto* gemma4 = model_type->mutable_gemma4();
  gemma4->set_max_num_patches(2520);
  gemma4->set_pooling_kernel_size(3);

  std::string file_data = CreateTestLiteRTLM(
      "IT", "google/gemma-4-2b-it", {"tf_lite_vision_encoder"}, &proto_meta);

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  const auto& llm = *result.llm_capability;
  EXPECT_EQ(llm.max_vision_token_budget, 280);
}

// Tests that a model without a vision encoder does not report the vision token
// budget of its model type (e.g. a text-only bundle of a multimodal family).
TEST(ModelInfoFileTest, GetModelInfo_NoVisionEncoder_NoVisionTokenBudget) {
  proto::LlmMetadata proto_meta;
  auto* gemma4 = proto_meta.mutable_llm_model_type()->mutable_gemma4();
  gemma4->set_max_num_patches(2520);
  gemma4->set_pooling_kernel_size(3);

  std::string file_data = CreateTestLiteRTLM(
      "IT", "google/gemma-4-2b-it", {"tf_lite_prefill_decode"}, &proto_meta);

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ASSERT_TRUE(result_or->llm_capability.has_value());
  EXPECT_FALSE(result_or->llm_capability->input_modalities.vision);
  EXPECT_EQ(result_or->llm_capability->max_vision_token_budget, -1);
}

TEST(ModelInfoFileTest,
     GetModelInfo_ExtractsMaxVisionTokenBudget_GenericModel) {
  proto::LlmMetadata proto_meta;
  auto* model_type = proto_meta.mutable_llm_model_type();
  auto* generic = model_type->mutable_generic_model();
  generic->set_max_num_patches(100);
  generic->set_pooling_kernel_size(2);

  std::string file_data = CreateTestLiteRTLM(
      "IT", "google/generic-it", {"tf_lite_vision_encoder"}, &proto_meta);

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  const auto& llm = *result.llm_capability;
  EXPECT_EQ(llm.max_vision_token_budget, 25);
}

TEST(ModelInfoFileTest,
     GetModelInfo_ExtractsMaxVisionTokenBudget_GenericModel_DefaultPooling) {
  proto::LlmMetadata proto_meta;
  auto* model_type = proto_meta.mutable_llm_model_type();
  auto* generic = model_type->mutable_generic_model();
  generic->set_max_num_patches(100);

  std::string file_data = CreateTestLiteRTLM(
      "IT", "google/generic-it", {"tf_lite_vision_encoder"}, &proto_meta);

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  const auto& llm = *result.llm_capability;
  EXPECT_EQ(llm.max_vision_token_budget, 100);  // Defaults to 1
}

TEST(ModelInfoFileTest, GetModelInfo_ExtractsMaxVisionTokenBudget_Lfm2) {
  proto::LlmMetadata proto_meta;
  auto* model_type = proto_meta.mutable_llm_model_type();
  auto* lfm2 = model_type->mutable_lfm2();
  lfm2->set_max_num_patches(180);
  lfm2->set_pooling_kernel_size(3);

  std::string file_data = CreateTestLiteRTLM(
      "IT", "google/lfm2-it", {"tf_lite_vision_encoder"}, &proto_meta);

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  const auto& llm = *result.llm_capability;
  EXPECT_EQ(llm.max_vision_token_budget, 20);
}

TEST(ModelInfoFileTest,
     GetModelInfo_ExtractsMaxVisionTokenBudget_Lfm2_DefaultPooling) {
  proto::LlmMetadata proto_meta;
  auto* model_type = proto_meta.mutable_llm_model_type();
  auto* lfm2 = model_type->mutable_lfm2();
  lfm2->set_max_num_patches(180);

  std::string file_data = CreateTestLiteRTLM(
      "IT", "google/lfm2-it", {"tf_lite_vision_encoder"}, &proto_meta);

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  const auto& llm = *result.llm_capability;
  EXPECT_EQ(llm.max_vision_token_budget, 45);  // Defaults to 2
}

TEST(ModelInfoFileTest,
     GetModelInfo_ExtractsMaxVisionTokenBudget_Gemma4_DefaultPooling) {
  proto::LlmMetadata proto_meta;
  auto* model_type = proto_meta.mutable_llm_model_type();
  auto* gemma4 = model_type->mutable_gemma4();
  gemma4->set_max_num_patches(2520);

  std::string file_data = CreateTestLiteRTLM(
      "IT", "google/gemma-4-2b-it", {"tf_lite_vision_encoder"}, &proto_meta);

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  const auto& llm = *result.llm_capability;
  EXPECT_EQ(llm.max_vision_token_budget, 280);  // Defaults to 3
}

TEST(ModelInfoFileTest,
     GetModelInfo_ExtractsMaxVisionTokenBudget_Qwen4_Defaults) {
  proto::LlmMetadata proto_meta;
  proto_meta.mutable_llm_model_type()->mutable_qwen4();

  std::string file_data = CreateTestLiteRTLM(
      "IT", "Qwen/Qwen4-35B-A3B", {"tf_lite_vision_encoder"}, &proto_meta);

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  const auto& llm = *result.llm_capability;
  EXPECT_EQ(llm.max_vision_token_budget, 576);  // 2304 / (2 * 2)
  EXPECT_FALSE(llm.input_modalities.video);
}

// Tests that a text-only Qwen4 bundle (empty `qwen4 {}`, no vision encoder)
// does not report the default Qwen4 vision token budget.
TEST(ModelInfoFileTest, GetModelInfo_TextOnlyQwen4_NoVisionTokenBudget) {
  proto::LlmMetadata proto_meta;
  proto_meta.mutable_llm_model_type()->mutable_qwen4();

  std::string file_data = CreateTestLiteRTLM(
      "IT", "Qwen/qwen4_moe_35b_a3b", {"tf_lite_prefill_decode"}, &proto_meta);

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ASSERT_TRUE(result_or->llm_capability.has_value());
  const auto& llm = *result_or->llm_capability;
  EXPECT_FALSE(llm.input_modalities.vision);
  EXPECT_EQ(llm.max_vision_token_budget, -1);
}

TEST(ModelInfoFileTest, GetModelInfo_Qwen4TemporalPatchSize_ReportsVideo) {
  proto::LlmMetadata proto_meta;
  proto_meta.mutable_llm_model_type()->mutable_qwen4()->set_temporal_patch_size(
      2);

  std::string file_data = CreateTestLiteRTLM(
      "IT", "Qwen/Qwen4-35B-A3B", {"tf_lite_vision_encoder"}, &proto_meta);

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  const auto& llm = *result.llm_capability;
  EXPECT_TRUE(llm.input_modalities.vision);
  EXPECT_TRUE(llm.input_modalities.video);
  EXPECT_EQ(llm.video_supported_backends.cpu,
            llm.vision_supported_backends.cpu);
  EXPECT_EQ(llm.video_supported_backends.gpu,
            llm.vision_supported_backends.gpu);
}

TEST(ModelInfoFileTest,
     GetModelInfo_Qwen4TemporalPatchSizeWithoutVision_NoVideo) {
  proto::LlmMetadata proto_meta;
  proto_meta.mutable_llm_model_type()->mutable_qwen4()->set_temporal_patch_size(
      2);

  std::string file_data =
      CreateTestLiteRTLM("IT", "Qwen/Qwen4-35B-A3B", {}, &proto_meta);

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  EXPECT_FALSE(result.llm_capability->input_modalities.video);
}

// Tests that unconfigured capability flags return std::nullopt for
// older models.
TEST(ModelInfoFileTest, GetModelInfo_NoExplicitCapabilities_ReturnsFalse) {
  proto::LlmMetadata proto_meta;
  proto_meta.set_max_num_tokens(2048);  // Default context size.
  // Do not set explicit supports_thinking/supports_function_calling

  std::string file_data = CreateTestLiteRTLM(
      "IT", "google/gemma-3-1b-it", {"tf_lite_audio_encoder_hw"}, &proto_meta);

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  const auto& llm = *result.llm_capability;
  EXPECT_EQ(llm.supports_thinking, false);
  EXPECT_EQ(llm.supports_function_calling, false);
  EXPECT_EQ(llm.max_context_tokens, 2048);
  EXPECT_FALSE(llm.is_dynamic_context);

  EXPECT_TRUE(llm.input_modalities.text);
  EXPECT_TRUE(llm.input_modalities.audio);
  EXPECT_FALSE(llm.input_modalities.vision);
  EXPECT_FALSE(llm.input_modalities.video);

  // Check default fallback sampler parameters (proto defaults)
  EXPECT_EQ(llm.default_sampler_params.type, SamplerType::kUnspecified);
  EXPECT_EQ(llm.default_sampler_params.k, 0);
  EXPECT_FLOAT_EQ(llm.default_sampler_params.p, 0.0f);
  EXPECT_FLOAT_EQ(llm.default_sampler_params.temperature, 0.0f);
}

// Tests that standard defaults and FlatBuffer scanner fallbacks are filled
// correctly when no LlmMetadata proto is packed in the container file.
TEST(ModelInfoFileTest, GetModelInfo_NoLlmProto_FillsDefaultsAndScanning) {
  std::string file_data =
      CreateTestLiteRTLM("IT", "google/gemma-3-1b-it",
                         {"tf_lite_vision_encoder", "tf_lite_mtp_drafter"},
                         /*llm_metadata_proto=*/nullptr);

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  const auto& llm = *result.llm_capability;

  EXPECT_TRUE(llm.input_modalities.text);
  EXPECT_TRUE(llm.input_modalities.vision);
  EXPECT_FALSE(llm.input_modalities.audio);
  EXPECT_FALSE(llm.input_modalities.video);
  EXPECT_TRUE(llm.supports_speculative_decoding);

  EXPECT_EQ(llm.supports_thinking, false);
  EXPECT_EQ(llm.supports_function_calling, false);

  // Check default fallback sampler parameters (proto defaults)
  EXPECT_EQ(llm.default_sampler_params.type, SamplerType::kUnspecified);
  EXPECT_EQ(llm.default_sampler_params.k, 0);
  EXPECT_FLOAT_EQ(llm.default_sampler_params.p, 0.0f);
  EXPECT_FLOAT_EQ(llm.default_sampler_params.temperature, 0.0f);
}

// Tests that explicit false capability values in the proto are parsed as false.
TEST(ModelInfoFileTest, GetModelInfo_ExplicitFalseCapabilities_ReturnsFalse) {
  proto::LlmMetadata proto_meta;
  proto_meta.set_supports_thinking(false);
  proto_meta.set_supports_function_calling(false);

  std::string file_data = CreateTestLiteRTLM(
      "IT", "google/gemma-3-1b-it", {}, &proto_meta);

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  const auto& llm = *result.llm_capability;
  EXPECT_EQ(llm.supports_thinking, false);
  EXPECT_EQ(llm.supports_function_calling, false);
}

// Tests that the parser returns an invalid argument status if the input
// stream is corrupted.
TEST(ModelInfoFileTest, GetModelInfo_InvalidStream_ReturnsError) {
  std::istringstream stream("invalid_data");
  EXPECT_THAT(GetModelInfo(stream),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ModelInfoFileTest, GetModelInfo_ExtractsSupportedVisionTokenLengths) {
  // Generate a mock TFLite model with 3 vision signatures of sizes 1024, 64,
  // 256.
  std::string tflite_model = CreateMinimalTFLiteModel({1024, 64, 256});

  std::string file_data = CreateTestLiteRTLM(
      /*model_class=*/"", /*tf_hub_model_id=*/"", {"tf_lite_vision_encoder"},
      /*llm_metadata_proto=*/nullptr, {tflite_model});

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  const auto& llm = *result.llm_capability;

  // Modality should be detected
  EXPECT_TRUE(llm.input_modalities.vision);

  // Lengths should be extracted, sorted, and unique
  ASSERT_TRUE(llm.vision_signature_selection.has_value());
  EXPECT_THAT(*llm.vision_signature_selection,
              ::testing::ElementsAre(64, 256, 1024));
}

TEST(ModelInfoFileTest, GetModelInfo_NoVision_ReturnsNullopt) {
  // Text-only model (no vision section)
  std::string file_data = CreateTestLiteRTLM("IT", "google/gemma-3-1b-it",
                                             {"tf_lite_audio_encoder_hw"});

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  const auto& llm = *result.llm_capability;

  EXPECT_FALSE(llm.input_modalities.vision);
  // Should return null opt (not supported)
  EXPECT_FALSE(llm.vision_signature_selection.has_value());
}

TEST(ModelInfoFileTest, GetModelInfo_VisionModelNoSignatures_ReturnsNullopt) {
  // Vision model without signature defs (e.g. legacy model or adapter).
  std::string tflite_model = CreateMinimalTFLiteModel({});

  std::string file_data = CreateTestLiteRTLM(
      /*model_class=*/"", /*tf_hub_model_id=*/"", {"tf_lite_vision_encoder"},
      /*llm_metadata_proto=*/nullptr, {tflite_model});

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  const auto& llm = *result.llm_capability;

  EXPECT_TRUE(llm.input_modalities.vision);
  EXPECT_FALSE(llm.vision_signature_selection.has_value());
}

TEST(ModelInfoFileTest, GetModelInfo_CorruptVisionModel_ReturnsError) {
  // We specify we have a vision encoder, but we pass invalid dummy payload
  // (corrupt).
  std::string file_data = CreateTestLiteRTLM(
      /*model_class=*/"", /*tf_hub_model_id=*/"", {"tf_lite_vision_encoder"},
      /*llm_metadata_proto=*/nullptr, {"corrupt_dummy_data_not_a_flatbuffer"});

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  // Should fail-fast and return error status (Strict check)
  EXPECT_THAT(result_or, StatusIs(absl::StatusCode::kInternal));
}

TEST(ModelInfoFileTest, GetModelInfo_NoBackendConstraints_DefaultsToCpuAndGpu) {
  std::string file_data = CreateTestLiteRTLMWithConfigs(
      /*model_class=*/"", /*tf_hub_model_id=*/"",
      {{"tf_lite_prefill_decode", "", "main_payload"}});

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  const auto& llm = *result.llm_capability;

  EXPECT_TRUE(llm.text_supported_backends.cpu);
  EXPECT_TRUE(llm.text_supported_backends.gpu);
  EXPECT_FALSE(llm.text_supported_backends.npu);
  EXPECT_EQ(llm.text_supported_backends.default_backend, BackendType::kCpu);
}

TEST(ModelInfoFileTest, GetModelInfo_CpuBackendConstraint_CpuOnly) {
  std::string file_data = CreateTestLiteRTLMWithConfigs(
      /*model_class=*/"", /*tf_hub_model_id=*/"",
      {{"tf_lite_prefill_decode", "cpu", "main_payload"}});

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  const auto& llm = *result.llm_capability;

  EXPECT_TRUE(llm.text_supported_backends.cpu);
  EXPECT_FALSE(llm.text_supported_backends.gpu);
  EXPECT_FALSE(llm.text_supported_backends.npu);
  EXPECT_EQ(llm.text_supported_backends.default_backend, BackendType::kCpu);
}

TEST(ModelInfoFileTest, GetModelInfo_GpuBackendConstraint_GpuOnly) {
  std::string file_data = CreateTestLiteRTLMWithConfigs(
      /*model_class=*/"", /*tf_hub_model_id=*/"",
      {{"tf_lite_prefill_decode", "gpu_artisan", "main_payload"}});

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  const auto& llm = *result.llm_capability;

  EXPECT_FALSE(llm.text_supported_backends.cpu);
  EXPECT_TRUE(llm.text_supported_backends.gpu);
  EXPECT_FALSE(llm.text_supported_backends.npu);
  EXPECT_EQ(llm.text_supported_backends.default_backend, BackendType::kGpu);
}

TEST(ModelInfoFileTest, GetModelInfo_CpuArtisanBackendConstraint_Ignored) {
  std::string file_data = CreateTestLiteRTLMWithConfigs(
      /*model_class=*/"", /*tf_hub_model_id=*/"",
      {{"tf_lite_prefill_decode", "cpu_artisan", "main_payload"}});

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  const auto& llm = *result.llm_capability;

  EXPECT_FALSE(llm.text_supported_backends.cpu);
  EXPECT_FALSE(llm.text_supported_backends.gpu);
  EXPECT_FALSE(llm.text_supported_backends.npu);
  EXPECT_EQ(llm.text_supported_backends.default_backend,
            BackendType::kUnspecified);
}

TEST(ModelInfoFileTest, GetModelInfo_GpuAndNpuBackendConstraints_GpuAndNpu) {
  std::string file_data = CreateTestLiteRTLMWithConfigs(
      /*model_class=*/"", /*tf_hub_model_id=*/"",
      {{"tf_lite_prefill_decode", "gpu, npu", "main_payload"}});

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  const auto& llm = *result.llm_capability;

  EXPECT_FALSE(llm.text_supported_backends.cpu);
  EXPECT_TRUE(llm.text_supported_backends.gpu);
  EXPECT_TRUE(llm.text_supported_backends.npu);
  EXPECT_EQ(llm.text_supported_backends.default_backend, BackendType::kGpu);
}

TEST(ModelInfoFileTest, GetModelInfo_AuxModelPresent_ForcesNpu) {
  std::string file_data = CreateTestLiteRTLMWithConfigs(
      /*model_class=*/"", /*tf_hub_model_id=*/"",
      {{"tf_lite_prefill_decode", "cpu", "main_payload"},
       {"tf_lite_aux", "", "aux_payload"}});

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  const auto& llm = *result.llm_capability;

  EXPECT_TRUE(llm.text_supported_backends.cpu);
  EXPECT_FALSE(llm.text_supported_backends.gpu);
  EXPECT_TRUE(llm.text_supported_backends.npu);
  EXPECT_EQ(llm.text_supported_backends.default_backend, BackendType::kCpu);
}

TEST(ModelInfoFileTest, GetModelInfo_MinRuntimeVersionExposed) {
  proto::LlmMetadata llm_metadata;
  llm_metadata.set_min_runtime_version("0.12.3");

  std::string file_data = CreateTestLiteRTLMWithConfigs(
      /*model_class=*/"", /*tf_hub_model_id=*/"",
      {{"tf_lite_prefill_decode", "", "main_payload"}},
      &llm_metadata);

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  const auto& llm = *result.llm_capability;

  EXPECT_EQ(llm.min_runtime_version, "0.12.3");
}

TEST(ModelInfoFileTest, GetModelInfo_ArtisanModelType_GpuOnly) {
  std::string file_data = CreateTestLiteRTLMWithConfigs(
      /*model_class=*/"", /*tf_hub_model_id=*/"",
      {{"tf_lite_artisan_text_decoder", "gpu_artisan", "main_payload"}});

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  const auto& llm = *result.llm_capability;

  EXPECT_FALSE(llm.text_supported_backends.cpu);
  EXPECT_TRUE(llm.text_supported_backends.gpu);
  EXPECT_FALSE(llm.text_supported_backends.npu);
}

TEST(ModelInfoFileTest, GetModelInfo_ArtisanModelType_NpuOnly) {
  std::string file_data = CreateTestLiteRTLMWithConfigs(
      /*model_class=*/"", /*tf_hub_model_id=*/"",
      {{"tf_lite_artisan_text_decoder", "google_tensor_artisan",
        "main_payload"}});

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);
  ASSERT_TRUE(result.llm_capability.has_value());
  const auto& llm = *result.llm_capability;

  EXPECT_FALSE(llm.text_supported_backends.cpu);
  EXPECT_FALSE(llm.text_supported_backends.gpu);
  EXPECT_TRUE(llm.text_supported_backends.npu);
  EXPECT_EQ(llm.text_supported_backends.npu_brand, NpuBrand::kGoogleTensor);
  EXPECT_EQ(llm.text_supported_backends.default_backend, BackendType::kNpu);
}

TEST(ModelInfoFileTest, GetModelInfo_ArtisanGpuModel_DynamicContext) {
  proto::LlmMetadata llm_metadata;
  // Not prime: artisan GPU models are dynamic regardless of the value.
  llm_metadata.set_max_num_tokens(8192);

  std::string file_data = CreateTestLiteRTLMWithConfigs(
      /*model_class=*/"", /*tf_hub_model_id=*/"",
      {{"tf_lite_artisan_text_decoder", "gpu_artisan", "main_payload"}},
      &llm_metadata);

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ASSERT_TRUE(result_or->llm_capability.has_value());
  EXPECT_EQ(result_or->llm_capability->max_context_tokens, 8192);
  EXPECT_TRUE(result_or->llm_capability->is_dynamic_context);
}

TEST(ModelInfoFileTest,
     GetModelInfo_ArtisanGpuModelWithoutMaxNumTokens_DynamicContext) {
  std::string file_data = CreateTestLiteRTLMWithConfigs(
      /*model_class=*/"", /*tf_hub_model_id=*/"",
      {{"tf_lite_artisan_text_decoder", "gpu_artisan", "main_payload"}});

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ASSERT_TRUE(result_or->llm_capability.has_value());
  EXPECT_EQ(result_or->llm_capability->max_context_tokens, 0);
  EXPECT_TRUE(result_or->llm_capability->is_dynamic_context);
}

TEST(ModelInfoFileTest, GetModelInfo_ArtisanNpuModel_NotDynamicContext) {
  proto::LlmMetadata llm_metadata;
  llm_metadata.set_max_num_tokens(8192);

  std::string file_data = CreateTestLiteRTLMWithConfigs(
      /*model_class=*/"", /*tf_hub_model_id=*/"",
      {{"tf_lite_artisan_text_decoder", "google_tensor_artisan",
        "main_payload"}},
      &llm_metadata);

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ASSERT_TRUE(result_or->llm_capability.has_value());
  EXPECT_EQ(result_or->llm_capability->max_context_tokens, 8192);
  EXPECT_FALSE(result_or->llm_capability->is_dynamic_context);
}

TEST(ModelInfoFileTest,
     GetModelInfo_ArtisanGpuModel_SupportsSpeculativeDecodingBoolMetadata) {
  {
    std::string file_data = CreateTestLiteRTLMWithConfigs(
        /*model_class=*/"", /*tf_hub_model_id=*/"",
        {TFLiteSectionConfig{
            .model_type = "tf_lite_artisan_text_decoder",
            .backend_constraint = "gpu_artisan",
            .payload = "main_payload",
        }});
    std::istringstream stream(file_data, std::ios::binary);
    auto model_info = GetModelInfo(stream);
    ASSERT_OK(model_info);
    ASSERT_TRUE(model_info->llm_capability.has_value());
    EXPECT_FALSE(model_info->llm_capability->supports_speculative_decoding);
  }

  {
    std::string file_data = CreateTestLiteRTLMWithConfigs(
        /*model_class=*/"", /*tf_hub_model_id=*/"",
        {TFLiteSectionConfig{
            .model_type = "tf_lite_artisan_text_decoder",
            .backend_constraint = "gpu_artisan",
            .payload = "main_payload",
            .extra_bool_items = {{"supports_speculative_decoding", true}},
        }});
    std::istringstream stream(file_data, std::ios::binary);
    auto model_info = GetModelInfo(stream);
    ASSERT_OK(model_info);
    ASSERT_TRUE(model_info->llm_capability.has_value());
    EXPECT_TRUE(model_info->llm_capability->supports_speculative_decoding);
  }

  {
    std::string file_data = CreateTestLiteRTLMWithConfigs(
        /*model_class=*/"", /*tf_hub_model_id=*/"",
        {TFLiteSectionConfig{
            .model_type = "tf_lite_artisan_text_decoder",
            .backend_constraint = "gpu_artisan",
            .payload = "main_payload",
            .extra_bool_items = {{"supports_speculative_decoding", false}},
        }});
    std::istringstream stream(file_data, std::ios::binary);
    auto model_info = GetModelInfo(stream);
    ASSERT_OK(model_info);
    ASSERT_TRUE(model_info->llm_capability.has_value());
    EXPECT_FALSE(model_info->llm_capability->supports_speculative_decoding);
  }
}

TEST(ModelInfoFileTest,
     GetModelInfo_ArtisanGpuModel_SupportsSpeculativeDecodingStringMetadata) {
  {
    std::string file_data = CreateTestLiteRTLMWithConfigs(
        /*model_class=*/"", /*tf_hub_model_id=*/"",
        {TFLiteSectionConfig{
            .model_type = "tf_lite_artisan_text_decoder",
            .backend_constraint = "gpu_artisan",
            .payload = "main_payload",
            .extra_string_items = {{"supports_speculative_decoding", "TRUE"}},
        }});
    std::istringstream stream(file_data, std::ios::binary);
    auto model_info = GetModelInfo(stream);
    ASSERT_OK(model_info);
    ASSERT_TRUE(model_info->llm_capability.has_value());
    EXPECT_TRUE(model_info->llm_capability->supports_speculative_decoding);
  }

  {
    std::string file_data = CreateTestLiteRTLMWithConfigs(
        /*model_class=*/"", /*tf_hub_model_id=*/"",
        {TFLiteSectionConfig{
            .model_type = "tf_lite_artisan_text_decoder",
            .backend_constraint = "gpu_artisan",
            .payload = "main_payload",
            .extra_string_items = {{"supports_speculative_decoding", "false"}},
        }});
    std::istringstream stream(file_data, std::ios::binary);
    auto model_info = GetModelInfo(stream);
    ASSERT_OK(model_info);
    ASSERT_TRUE(model_info->llm_capability.has_value());
    EXPECT_FALSE(model_info->llm_capability->supports_speculative_decoding);
  }
}

TEST(ModelInfoFileTest,
     GetModelInfo_NonMainSection_SupportsSpeculativeDecodingIgnored) {
  std::string file_data = CreateTestLiteRTLMWithConfigs(
      /*model_class=*/"", /*tf_hub_model_id=*/"",
      {
          TFLiteSectionConfig{
              .model_type = "tf_lite_artisan_text_decoder",
              .backend_constraint = "gpu_artisan",
              .payload = "main_payload",
          },
          TFLiteSectionConfig{
              .model_type = "tf_lite_vision_encoder",
              .backend_constraint = "gpu",
              .extra_bool_items = {{"supports_speculative_decoding", true}},
          },
      });
  std::istringstream stream(file_data, std::ios::binary);
  auto model_info = GetModelInfo(stream);
  ASSERT_OK(model_info);
  ASSERT_TRUE(model_info->llm_capability.has_value());
  EXPECT_FALSE(model_info->llm_capability->supports_speculative_decoding);
}

TEST(ModelInfoFileTest, GetModelInfo_BackendConstraintPreference) {
  // "gpu,cpu" should default to GPU
  {
    std::string file_data = CreateTestLiteRTLMWithConfigs(
        /*model_class=*/"", /*tf_hub_model_id=*/"",
        {{"tf_lite_prefill_decode", "gpu,cpu", "main_payload"}});
    std::istringstream stream(file_data, std::ios::binary);
    auto result_or = GetModelInfo(stream);
    ASSERT_OK(result_or);
    const auto& llm = *result_or->llm_capability;
    EXPECT_TRUE(llm.text_supported_backends.cpu);
    EXPECT_TRUE(llm.text_supported_backends.gpu);
    EXPECT_EQ(llm.text_supported_backends.default_backend, BackendType::kGpu);
  }

  // "cpu,gpu" should default to CPU
  {
    std::string file_data = CreateTestLiteRTLMWithConfigs(
        /*model_class=*/"", /*tf_hub_model_id=*/"",
        {{"tf_lite_prefill_decode", "cpu,gpu", "main_payload"}});
    std::istringstream stream(file_data, std::ios::binary);
    auto result_or = GetModelInfo(stream);
    ASSERT_OK(result_or);
    const auto& llm = *result_or->llm_capability;
    EXPECT_TRUE(llm.text_supported_backends.cpu);
    EXPECT_TRUE(llm.text_supported_backends.gpu);
    EXPECT_EQ(llm.text_supported_backends.default_backend, BackendType::kCpu);
  }
}

std::string CreateMockNpuTfliteModel(const std::string& dispatch_name) {
  flatbuffers::FlatBufferBuilder fbb;

  flexbuffers::Builder flex_builder;
  flex_builder.Map([&]() {
    flex_builder.String("name", dispatch_name);
    flex_builder.Int("bytecode_offset", 0);
    flex_builder.Int("bytecode_size", 0);
  });
  flex_builder.Finish();
  auto opt_vec = fbb.CreateVector(flex_builder.GetBuffer());

  auto custom_code = fbb.CreateString("DISPATCH_OP");
  auto op_code = tflite::CreateOperatorCode(
      fbb, tflite::BuiltinOperator_CUSTOM, custom_code);
  std::vector<flatbuffers::Offset<tflite::OperatorCode>> op_codes = {op_code};
  auto op_codes_vec = fbb.CreateVector(op_codes);

  std::vector<int32_t> inputs = {};
  std::vector<int32_t> outputs = {};
  auto op = tflite::CreateOperator(
      fbb, 0, fbb.CreateVector(inputs), fbb.CreateVector(outputs),
      tflite::BuiltinOptions_NONE, 0, opt_vec,
      tflite::CustomOptionsFormat_FLEXBUFFERS);
  std::vector<flatbuffers::Offset<tflite::Operator>> ops = {op};

  std::vector<flatbuffers::Offset<tflite::Tensor>> tensors = {};
  auto subgraph = tflite::CreateSubGraph(
      fbb, fbb.CreateVector(tensors), fbb.CreateVector(inputs),
      fbb.CreateVector(outputs), fbb.CreateVector(ops));
  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs = {subgraph};
  auto subgraphs_vec = fbb.CreateVector(subgraphs);

  auto model = tflite::CreateModel(fbb, 3, op_codes_vec, subgraphs_vec);
  tflite::FinishModelBuffer(fbb, model);

  const uint8_t* buf = fbb.GetBufferPointer();
  size_t size = fbb.GetSize();
  return std::string(reinterpret_cast<const char*>(buf), size);
}

std::string CreateMockNpuTfliteModelWithStamp(
    const std::string& dispatch_name, const std::string& soc_manufacturer,
    const std::string& soc_name) {
  flatbuffers::FlatBufferBuilder fbb;

  flexbuffers::Builder flex_builder;
  flex_builder.Map([&]() {
    flex_builder.String("name", dispatch_name);
    flex_builder.Int("bytecode_offset", 0);
    flex_builder.Int("bytecode_size", 0);
  });
  flex_builder.Finish();
  auto opt_vec = fbb.CreateVector(flex_builder.GetBuffer());

  auto custom_code = fbb.CreateString("DISPATCH_OP");
  auto op_code = tflite::CreateOperatorCode(fbb, tflite::BuiltinOperator_CUSTOM,
                                            custom_code);
  std::vector<flatbuffers::Offset<tflite::OperatorCode>> op_codes = {op_code};
  auto op_codes_vec = fbb.CreateVector(op_codes);

  std::vector<int32_t> inputs = {};
  auto inputs_vec = fbb.CreateVector(inputs);
  std::vector<int32_t> outputs = {};
  auto outputs_vec = fbb.CreateVector(outputs);
  auto op = tflite::CreateOperator(fbb, 0, inputs_vec, outputs_vec,
                                   tflite::BuiltinOptions_NONE, 0, opt_vec,
                                   tflite::CustomOptionsFormat_FLEXBUFFERS);
  std::vector<flatbuffers::Offset<tflite::Operator>> ops = {op};
  auto ops_vec = fbb.CreateVector(ops);

  std::vector<flatbuffers::Offset<tflite::Tensor>> tensors = {};
  auto tensors_vec = fbb.CreateVector(tensors);
  auto subgraph = tflite::CreateSubGraph(fbb, tensors_vec, inputs_vec,
                                         outputs_vec, ops_vec);
  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs = {subgraph};
  auto subgraphs_vec = fbb.CreateVector(subgraphs);

  // LiteRtStamp: 125 bytes manufacturer, 125 bytes model
  std::vector<uint8_t> stamp_data(250, 0);
  gtl::c_memcpy(stamp_data, soc_manufacturer,
                std::min(soc_manufacturer.size(), size_t{124}));
  gtl::c_memcpy(absl::MakeSpan(stamp_data).subspan(125), soc_name,
                std::min(soc_name.size(), size_t{124}));
  auto stamp_vec = fbb.CreateVector(stamp_data);

  std::vector<uint8_t> empty_data = {};
  auto empty_vec = fbb.CreateVector(empty_data);

  std::vector<flatbuffers::Offset<tflite::Buffer>> buffers;
  buffers.push_back(tflite::CreateBuffer(fbb, empty_vec));
  buffers.push_back(tflite::CreateBuffer(fbb, stamp_vec));
  auto buffers_vec = fbb.CreateVector(buffers);

  auto stamp_name = fbb.CreateString("LiteRtStamp");
  std::vector<flatbuffers::Offset<tflite::Metadata>> metadata;
  metadata.push_back(tflite::CreateMetadata(fbb, stamp_name, /*buffer=*/1));
  auto metadata_vec = fbb.CreateVector(metadata);

  auto model = tflite::CreateModel(fbb, 3, op_codes_vec, subgraphs_vec,
                                   /*description=*/0, buffers_vec,
                                   /*metadata_buffer=*/0, metadata_vec);
  tflite::FinishModelBuffer(fbb, model);

  return std::string(reinterpret_cast<const char*>(fbb.GetBufferPointer()),
                     fbb.GetSize());
}

std::string CreateMockNpuTfliteModelWithSocFlexbuffer(
    const std::string& dispatch_name, const std::string& soc_name) {
  flatbuffers::FlatBufferBuilder fbb;

  flexbuffers::Builder flex_builder;
  flex_builder.Map([&]() {
    flex_builder.String("name", dispatch_name);
    flex_builder.String("soc_name", soc_name);
    flex_builder.Int("bytecode_offset", 0);
    flex_builder.Int("bytecode_size", 0);
  });
  flex_builder.Finish();
  auto opt_vec = fbb.CreateVector(flex_builder.GetBuffer());

  auto custom_code = fbb.CreateString("DISPATCH_OP");
  auto op_code = tflite::CreateOperatorCode(fbb, tflite::BuiltinOperator_CUSTOM,
                                            custom_code);
  std::vector<flatbuffers::Offset<tflite::OperatorCode>> op_codes = {op_code};
  auto op_codes_vec = fbb.CreateVector(op_codes);

  std::vector<int32_t> inputs = {};
  auto inputs_vec = fbb.CreateVector(inputs);
  std::vector<int32_t> outputs = {};
  auto outputs_vec = fbb.CreateVector(outputs);
  auto op = tflite::CreateOperator(fbb, 0, inputs_vec, outputs_vec,
                                   tflite::BuiltinOptions_NONE, 0, opt_vec,
                                   tflite::CustomOptionsFormat_FLEXBUFFERS);
  std::vector<flatbuffers::Offset<tflite::Operator>> ops = {op};
  auto ops_vec = fbb.CreateVector(ops);

  std::vector<flatbuffers::Offset<tflite::Tensor>> tensors = {};
  auto tensors_vec = fbb.CreateVector(tensors);
  auto subgraph = tflite::CreateSubGraph(fbb, tensors_vec, inputs_vec,
                                         outputs_vec, ops_vec);
  std::vector<flatbuffers::Offset<tflite::SubGraph>> subgraphs = {subgraph};
  auto subgraphs_vec = fbb.CreateVector(subgraphs);

  auto model = tflite::CreateModel(fbb, 3, op_codes_vec, subgraphs_vec);
  tflite::FinishModelBuffer(fbb, model);

  return std::string(reinterpret_cast<const char*>(fbb.GetBufferPointer()),
                     fbb.GetSize());
}

TEST(ModelInfoFileTest, DetectsNpuBrandFromAuxModel) {
  // Test Qualcomm
  {
    std::string aux_payload = CreateMockNpuTfliteModel("qnn_partition_0");
    std::string litertlm_data = CreateTestLiteRTLMWithConfigs(
        "gemma", "gemma3",
        {
            {.model_type = "tf_lite_prefill_decode",
             .backend_constraint = "cpu,gpu"},
            {.model_type = "tf_lite_aux", .payload = aux_payload}
        });
    std::stringstream stream(litertlm_data);
    auto cap_or = GetModelInfo(stream);
    ASSERT_OK(cap_or.status());
    EXPECT_TRUE(cap_or->llm_capability->text_supported_backends.npu);
    EXPECT_EQ(cap_or->llm_capability->text_supported_backends.npu_brand,
              NpuBrand::kQualcomm);
  }

  // Test Google Tensor
  {
    std::string aux_payload = CreateMockNpuTfliteModel("subgraph_0_fn");
    std::string litertlm_data = CreateTestLiteRTLMWithConfigs(
        "gemma", "gemma3",
        {
            {.model_type = "tf_lite_prefill_decode",
             .backend_constraint = "cpu,gpu"},
            {.model_type = "tf_lite_aux", .payload = aux_payload}
        });
    std::stringstream stream(litertlm_data);
    auto cap_or = GetModelInfo(stream);
    ASSERT_OK(cap_or.status());
    EXPECT_TRUE(cap_or->llm_capability->text_supported_backends.npu);
    EXPECT_EQ(cap_or->llm_capability->text_supported_backends.npu_brand,
              NpuBrand::kGoogleTensor);
  }

  // Test MediaTek
  {
    std::string aux_payload = CreateMockNpuTfliteModel("Partition_0");
    std::string litertlm_data = CreateTestLiteRTLMWithConfigs(
        "gemma", "gemma3",
        {
            {.model_type = "tf_lite_prefill_decode",
             .backend_constraint = "cpu,gpu"},
            {.model_type = "tf_lite_aux", .payload = aux_payload}
        });
    std::stringstream stream(litertlm_data);
    auto cap_or = GetModelInfo(stream);
    ASSERT_OK(cap_or.status());
    EXPECT_TRUE(cap_or->llm_capability->text_supported_backends.npu);
    EXPECT_EQ(cap_or->llm_capability->text_supported_backends.npu_brand,
              NpuBrand::kMediaTek);
  }

  // Test Intel OpenVINO
  {
    std::string aux_payload = CreateMockNpuTfliteModel("openvino_partition_0");
    std::string litertlm_data = CreateTestLiteRTLMWithConfigs(
        "gemma", "gemma3",
        {{.model_type = "tf_lite_prefill_decode",
          .backend_constraint = "cpu,gpu"},
         {.model_type = "tf_lite_aux", .payload = aux_payload}});
    std::stringstream stream(litertlm_data);
    auto cap_or = GetModelInfo(stream);
    ASSERT_OK(cap_or.status());
    EXPECT_TRUE(cap_or->llm_capability->text_supported_backends.npu);
    EXPECT_EQ(cap_or->llm_capability->text_supported_backends.npu_brand,
              NpuBrand::kIntel);
  }

  // Test Samsung Exynos
  {
    std::string aux_payload = CreateMockNpuTfliteModel("exynos_partition_0");
    std::string litertlm_data = CreateTestLiteRTLMWithConfigs(
        "gemma", "gemma3",
        {{.model_type = "tf_lite_prefill_decode",
          .backend_constraint = "cpu,gpu"},
         {.model_type = "tf_lite_aux", .payload = aux_payload}});
    std::stringstream stream(litertlm_data);
    auto cap_or = GetModelInfo(stream);
    ASSERT_OK(cap_or.status());
    EXPECT_TRUE(cap_or->llm_capability->text_supported_backends.npu);
    EXPECT_EQ(cap_or->llm_capability->text_supported_backends.npu_brand,
              NpuBrand::kSamsung);
  }
}

TEST(ModelInfoFileTest, GetModelInfo_ExtractsSocNameFromSectionItems) {
  std::string litertlm_data =
      CreateTestLiteRTLMWithConfigs("gemma", "gemma4",
                                    {{.model_type = "tf_lite_prefill_decode",
                                      .backend_constraint = "npu",
                                      .soc_name = "SM8850"}});
  std::stringstream stream(litertlm_data);
  auto cap_or = GetModelInfo(stream);
  ASSERT_OK(cap_or.status());
  const auto& llm = *cap_or->llm_capability;
  EXPECT_TRUE(llm.text_supported_backends.npu);
  EXPECT_EQ(llm.text_supported_backends.soc_name, "SM8850");
  EXPECT_EQ(llm.text_supported_backends.default_backend, BackendType::kNpu);
}

TEST(ModelInfoFileTest, GetModelInfo_ExtractsSocNameFromSystemMetadata) {
  std::string litertlm_data = CreateTestLiteRTLMWithConfigs(
      "gemma", "gemma3",
      {{.model_type = "tf_lite_prefill_decode", .backend_constraint = "npu"}},
      /*llm_metadata_proto=*/nullptr,
      /*extra_system_entries=*/{{"target_soc", "SM8750"}});
  std::stringstream stream(litertlm_data);
  auto cap_or = GetModelInfo(stream);
  ASSERT_OK(cap_or.status());
  const auto& llm = *cap_or->llm_capability;
  EXPECT_TRUE(llm.text_supported_backends.npu);
  EXPECT_EQ(llm.text_supported_backends.soc_name, "SM8750");
}

TEST(ModelInfoFileTest, GetModelInfo_ExtractsNpuBrandAndSocFromLiteRtStamp) {
  // Test Qualcomm stamp
  {
    std::string aux_payload = CreateMockNpuTfliteModelWithStamp(
        "dispatch_op_0", "Qualcomm", "SM8850");
    std::string litertlm_data = CreateTestLiteRTLMWithConfigs(
        "gemma", "gemma4",
        {{.model_type = "tf_lite_prefill_decode", .backend_constraint = "npu"},
         {.model_type = "tf_lite_aux", .payload = aux_payload}});
    std::stringstream stream(litertlm_data);
    auto cap_or = GetModelInfo(stream);
    ASSERT_OK(cap_or.status());
    const auto& llm = *cap_or->llm_capability;
    EXPECT_TRUE(llm.text_supported_backends.npu);
    EXPECT_EQ(llm.text_supported_backends.npu_brand, NpuBrand::kQualcomm);
    EXPECT_EQ(llm.text_supported_backends.soc_name, "SM8850");
    EXPECT_EQ(llm.text_supported_backends.default_backend, BackendType::kNpu);
  }

  // Test Intel stamp
  {
    std::string aux_payload = CreateMockNpuTfliteModelWithStamp(
        "dispatch_op_0", "IntelOpenVINO", "PantherLake");
    std::string litertlm_data = CreateTestLiteRTLMWithConfigs(
        "gemma", "gemma4",
        {{.model_type = "tf_lite_prefill_decode", .backend_constraint = "npu"},
         {.model_type = "tf_lite_aux", .payload = aux_payload}});
    std::stringstream stream(litertlm_data);
    auto cap_or = GetModelInfo(stream);
    ASSERT_OK(cap_or.status());
    const auto& llm = *cap_or->llm_capability;
    EXPECT_TRUE(llm.text_supported_backends.npu);
    EXPECT_EQ(llm.text_supported_backends.npu_brand, NpuBrand::kIntel);
    EXPECT_EQ(llm.text_supported_backends.soc_name, "PantherLake");
    EXPECT_EQ(llm.text_supported_backends.default_backend, BackendType::kNpu);
  }

  // Test Samsung stamp
  {
    std::string aux_payload = CreateMockNpuTfliteModelWithStamp(
        "dispatch_op_0", "Samsung", "Exynos 2500");
    std::string litertlm_data = CreateTestLiteRTLMWithConfigs(
        "gemma", "gemma4",
        {{.model_type = "tf_lite_prefill_decode", .backend_constraint = "npu"},
         {.model_type = "tf_lite_aux", .payload = aux_payload}});
    std::stringstream stream(litertlm_data);
    auto cap_or = GetModelInfo(stream);
    ASSERT_OK(cap_or.status());
    const auto& llm = *cap_or->llm_capability;
    EXPECT_TRUE(llm.text_supported_backends.npu);
    EXPECT_EQ(llm.text_supported_backends.npu_brand, NpuBrand::kSamsung);
    EXPECT_EQ(llm.text_supported_backends.soc_name, "Exynos 2500");
    EXPECT_EQ(llm.text_supported_backends.default_backend, BackendType::kNpu);
  }
}

TEST(ModelInfoFileTest, GetModelInfo_ExtractsSocNameFromDispatchOpFlexbuffers) {
  std::string aux_payload = CreateMockNpuTfliteModelWithSocFlexbuffer(
      "Partition_0", "Dimensity 9400");
  std::string litertlm_data = CreateTestLiteRTLMWithConfigs(
      "gemma", "gemma3",
      {{.model_type = "tf_lite_prefill_decode",
        .backend_constraint = "cpu,gpu"},
       {.model_type = "tf_lite_aux", .payload = aux_payload}});
  std::stringstream stream(litertlm_data);
  auto cap_or = GetModelInfo(stream);
  ASSERT_OK(cap_or.status());
  const auto& llm = *cap_or->llm_capability;
  EXPECT_TRUE(llm.text_supported_backends.npu);
  EXPECT_EQ(llm.text_supported_backends.npu_brand, NpuBrand::kMediaTek);
  EXPECT_EQ(llm.text_supported_backends.soc_name, "Dimensity 9400");
}

TEST(ModelInfoFileTest, GetModelInfo_ModalitySpecificSupportedBackends) {
  std::string aux_payload = CreateMockNpuTfliteModel("qnn_partition_0");
  std::string litertlm_data = CreateTestLiteRTLMWithConfigs(
      /*model_class=*/"", /*tf_hub_model_id=*/"",
      {{.model_type = "tf_lite_prefill_decode", .backend_constraint = "cpu"},
       {.model_type = "tf_lite_vision_encoder", .backend_constraint = "gpu"},
       {.model_type = "tf_lite_audio_encoder_hw", .backend_constraint = "gpu"},
       {.model_type = "tf_lite_aux", .payload = aux_payload}});
  std::stringstream stream(litertlm_data);
  auto cap_or = GetModelInfo(stream);
  ASSERT_OK(cap_or.status());
  const auto& llm = *cap_or->llm_capability;

  // Text
  EXPECT_TRUE(llm.text_supported_backends.cpu);
  EXPECT_FALSE(llm.text_supported_backends.gpu);
  EXPECT_TRUE(llm.text_supported_backends.npu);
  EXPECT_EQ(llm.text_supported_backends.npu_brand, NpuBrand::kQualcomm);
  EXPECT_EQ(llm.text_supported_backends.default_backend, BackendType::kCpu);

  // Vision
  EXPECT_FALSE(llm.vision_supported_backends.cpu);
  EXPECT_TRUE(llm.vision_supported_backends.gpu);
  EXPECT_FALSE(llm.vision_supported_backends.npu);
  EXPECT_EQ(llm.vision_supported_backends.npu_brand, NpuBrand::kUnknown);
  EXPECT_EQ(llm.vision_supported_backends.default_backend, BackendType::kGpu);

  // Audio
  EXPECT_FALSE(llm.audio_supported_backends.cpu);
  EXPECT_TRUE(llm.audio_supported_backends.gpu);
  EXPECT_FALSE(llm.audio_supported_backends.npu);
  EXPECT_EQ(llm.audio_supported_backends.npu_brand, NpuBrand::kUnknown);
  EXPECT_EQ(llm.audio_supported_backends.default_backend, BackendType::kGpu);

  // Video (not present)
  EXPECT_FALSE(llm.video_supported_backends.cpu);
  EXPECT_FALSE(llm.video_supported_backends.gpu);
  EXPECT_FALSE(llm.video_supported_backends.npu);
  EXPECT_EQ(llm.video_supported_backends.default_backend,
            BackendType::kUnspecified);
}

TEST(ModelInfoFileTest,
     GetModelInfo_VisionEncoderConstraintTakesPrecedenceOverAdapter) {
  // Case A: Encoder (gpu) listed before Adapter (cpu)
  {
    std::string litertlm_data = CreateTestLiteRTLMWithConfigs(
        /*model_class=*/"", /*tf_hub_model_id=*/"",
        {
            {.model_type = "tf_lite_prefill_decode",
             .backend_constraint = "cpu"},
            {.model_type = "tf_lite_vision_encoder",
             .backend_constraint = "gpu"},
            {.model_type = "tf_lite_vision_adapter",
             .backend_constraint = "cpu"},
        });
    std::stringstream stream(litertlm_data);
    auto cap_or = GetModelInfo(stream);
    ASSERT_OK(cap_or.status());
    const auto& llm = *cap_or->llm_capability;

    EXPECT_FALSE(llm.vision_supported_backends.cpu);
    EXPECT_TRUE(llm.vision_supported_backends.gpu);
    EXPECT_FALSE(llm.vision_supported_backends.npu);
    EXPECT_EQ(llm.vision_supported_backends.default_backend, BackendType::kGpu);
  }

  // Case B: Adapter (cpu) listed before Encoder (gpu)
  {
    std::string litertlm_data = CreateTestLiteRTLMWithConfigs(
        /*model_class=*/"", /*tf_hub_model_id=*/"",
        {
            {.model_type = "tf_lite_prefill_decode",
             .backend_constraint = "cpu"},
            {.model_type = "tf_lite_vision_adapter",
             .backend_constraint = "cpu"},
            {.model_type = "tf_lite_vision_encoder",
             .backend_constraint = "gpu"},
        });
    std::stringstream stream(litertlm_data);
    auto cap_or = GetModelInfo(stream);
    ASSERT_OK(cap_or.status());
    const auto& llm = *cap_or->llm_capability;

    EXPECT_FALSE(llm.vision_supported_backends.cpu);
    EXPECT_TRUE(llm.vision_supported_backends.gpu);
    EXPECT_FALSE(llm.vision_supported_backends.npu);
    EXPECT_EQ(llm.vision_supported_backends.default_backend, BackendType::kGpu);
  }
}

TEST(ModelInfoFileTest,
     GetModelInfo_VisionEncoderUnconstrainedTakesPrecedenceOverAdapter) {
  // Case A: Unconstrained Encoder (supports CPU+GPU) before Adapter (cpu)
  {
    std::string litertlm_data = CreateTestLiteRTLMWithConfigs(
        /*model_class=*/"", /*tf_hub_model_id=*/"",
        {
            {.model_type = "tf_lite_prefill_decode",
             .backend_constraint = "cpu"},
            {.model_type = "tf_lite_vision_encoder", .backend_constraint = ""},
            {.model_type = "tf_lite_vision_adapter",
             .backend_constraint = "cpu"},
        });
    std::stringstream stream(litertlm_data);
    auto cap_or = GetModelInfo(stream);
    ASSERT_OK(cap_or.status());
    const auto& llm = *cap_or->llm_capability;

    EXPECT_TRUE(llm.vision_supported_backends.cpu);
    EXPECT_TRUE(llm.vision_supported_backends.gpu);
    EXPECT_FALSE(llm.vision_supported_backends.npu);
    EXPECT_EQ(llm.vision_supported_backends.default_backend, BackendType::kCpu);
  }

  // Case B: Adapter (cpu) before Unconstrained Encoder (supports CPU+GPU)
  {
    std::string litertlm_data = CreateTestLiteRTLMWithConfigs(
        /*model_class=*/"", /*tf_hub_model_id=*/"",
        {
            {.model_type = "tf_lite_prefill_decode",
             .backend_constraint = "cpu"},
            {.model_type = "tf_lite_vision_adapter",
             .backend_constraint = "cpu"},
            {.model_type = "tf_lite_vision_encoder", .backend_constraint = ""},
        });
    std::stringstream stream(litertlm_data);
    auto cap_or = GetModelInfo(stream);
    ASSERT_OK(cap_or.status());
    const auto& llm = *cap_or->llm_capability;

    EXPECT_TRUE(llm.vision_supported_backends.cpu);
    EXPECT_TRUE(llm.vision_supported_backends.gpu);
    EXPECT_FALSE(llm.vision_supported_backends.npu);
    EXPECT_EQ(llm.vision_supported_backends.default_backend, BackendType::kCpu);
  }
}

TEST(ModelInfoFileTest,
     GetModelInfo_AudioAndVideoEncoderConstraintTakesPrecedenceOverAuxiliary) {
  std::string litertlm_data = CreateTestLiteRTLMWithConfigs(
      /*model_class=*/"", /*tf_hub_model_id=*/"",
      {
          {.model_type = "tf_lite_prefill_decode", .backend_constraint = "cpu"},
          {.model_type = "tf_lite_audio_adapter", .backend_constraint = "cpu"},
          {.model_type = "tf_lite_audio_frontend", .backend_constraint = "cpu"},
          {.model_type = "tf_lite_audio_encoder_hw",
           .backend_constraint = "gpu"},
          {.model_type = "tf_lite_video_adapter", .backend_constraint = "cpu"},
          {.model_type = "tf_lite_video_encoder", .backend_constraint = "gpu"},
      });
  std::stringstream stream(litertlm_data);
  auto cap_or = GetModelInfo(stream);
  ASSERT_OK(cap_or.status());
  const auto& llm = *cap_or->llm_capability;

  EXPECT_FALSE(llm.audio_supported_backends.cpu);
  EXPECT_TRUE(llm.audio_supported_backends.gpu);
  EXPECT_FALSE(llm.audio_supported_backends.npu);
  EXPECT_EQ(llm.audio_supported_backends.default_backend, BackendType::kGpu);

  EXPECT_FALSE(llm.video_supported_backends.cpu);
  EXPECT_TRUE(llm.video_supported_backends.gpu);
  EXPECT_FALSE(llm.video_supported_backends.npu);
  EXPECT_EQ(llm.video_supported_backends.default_backend, BackendType::kGpu);
}

TEST(ModelInfoFileTest, GetModelInfo_AuxiliaryAdaptersIgnoredWithoutEncoders) {
  std::string litertlm_data = CreateTestLiteRTLMWithConfigs(
      /*model_class=*/"", /*tf_hub_model_id=*/"",
      {
          {.model_type = "tf_lite_vision_adapter", .backend_constraint = "gpu"},
          {.model_type = "tf_lite_audio_adapter", .backend_constraint = "gpu"},
          {.model_type = "tf_lite_audio_frontend", .backend_constraint = "gpu"},
          {.model_type = "tf_lite_video_adapter", .backend_constraint = "gpu"},
      });
  std::stringstream stream(litertlm_data);
  auto cap_or = GetModelInfo(stream);
  ASSERT_OK(cap_or.status());
  const auto& llm = *cap_or->llm_capability;

  EXPECT_FALSE(llm.input_modalities.vision);
  EXPECT_FALSE(llm.input_modalities.audio);
  EXPECT_FALSE(llm.input_modalities.video);

  EXPECT_FALSE(llm.vision_supported_backends.gpu);
  EXPECT_EQ(llm.vision_supported_backends.default_backend,
            BackendType::kUnspecified);

  EXPECT_FALSE(llm.audio_supported_backends.gpu);
  EXPECT_EQ(llm.audio_supported_backends.default_backend,
            BackendType::kUnspecified);

  EXPECT_FALSE(llm.video_supported_backends.gpu);
  EXPECT_EQ(llm.video_supported_backends.default_backend,
            BackendType::kUnspecified);
}

TEST(ModelInfoFileTest, StreamOperators_BackendTypeAndSupportedBackends) {
  // Test BackendType formatting
  {
    std::ostringstream ss;
    ss << BackendType::kCpu << " " << BackendType::kGpu << " "
       << BackendType::kNpu << " " << BackendType::kUnspecified;
    EXPECT_EQ(ss.str(), "CPU GPU NPU UNSPECIFIED");
  }

  // Test SupportedBackends formatting with CPU & GPU
  {
    SupportedBackends backends;
    backends.cpu = true;
    backends.gpu = true;
    backends.default_backend = BackendType::kCpu;
    std::ostringstream ss;
    ss << backends;
    EXPECT_EQ(ss.str(), "CPU GPU (Default: CPU)");
  }

  // Test SupportedBackends formatting with GPU preference
  {
    SupportedBackends backends;
    backends.cpu = true;
    backends.gpu = true;
    backends.default_backend = BackendType::kGpu;
    std::ostringstream ss;
    ss << backends;
    EXPECT_EQ(ss.str(), "CPU GPU (Default: GPU)");
  }

  // Test SupportedBackends formatting with NPU and SoC name
  {
    SupportedBackends backends;
    backends.npu = true;
    backends.npu_brand = NpuBrand::kQualcomm;
    backends.soc_name = "SM8850";
    backends.default_backend = BackendType::kNpu;
    std::ostringstream ss;
    ss << backends;
    EXPECT_EQ(ss.str(), "NPU (Qualcomm QNN SM8850) (Default: NPU)");
  }
}

// Tests that a magic-number context length in the TFLite prefill mask makes the
// context dynamic, while LlmMetadata max_num_tokens stays the default context
// size.
TEST(ModelInfoFileTest,
     GetModelInfo_DynamicContextFromTflite_DefaultTokensFromLlmMetadata) {
  proto::LlmMetadata proto_meta;
  proto_meta.set_max_num_tokens(2048);

  std::string file_data = CreateTestLiteRTLM(
      "IT", "google/gemma-3-1b-it", {"tf_lite_prefill_decode"}, &proto_meta,
      {CreateMinimalPrefillTFLiteModel(/*context_length=*/10007)});

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ASSERT_TRUE(result_or->llm_capability.has_value());
  EXPECT_EQ(result_or->llm_capability->max_context_tokens, 2048);
  EXPECT_TRUE(result_or->llm_capability->is_dynamic_context);
}

// Tests that a static TFLite graph is not dynamic even if LlmMetadata
// max_num_tokens is a prime number.
TEST(ModelInfoFileTest, GetModelInfo_StaticTflite_IgnoresPrimeLlmMetadata) {
  proto::LlmMetadata proto_meta;
  proto_meta.set_max_num_tokens(10007);  // Prime number

  // 2025 is an odd composite number (45 * 45). Tests prime search divisor loop.
  std::string file_data = CreateTestLiteRTLM(
      "IT", "google/gemma-3-1b-it", {"tf_lite_prefill_decode"}, &proto_meta,
      {CreateMinimalPrefillTFLiteModel(/*context_length=*/2025)});

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ASSERT_TRUE(result_or->llm_capability.has_value());
  EXPECT_EQ(result_or->llm_capability->max_context_tokens, 10007);
  EXPECT_FALSE(result_or->llm_capability->is_dynamic_context);
}

// Tests an NPU-style graph without LlmMetadata max_num_tokens: the context size
// is the KV-cache size (below the engine default), not the prefill mask's last
// dimension (KV-cache size plus prefill length), and the decode mask (KV-cache
// size plus one, here a prime number) does not make the context dynamic.
TEST(ModelInfoFileTest, GetModelInfo_NpuLayout_ContextFromKvCacheSize) {
  std::string tflite_model = CreateLlmTFLiteModel({
      {"prefill_128",
       {{"mask_global", {1, 1, 128, 768}},
        {"kv_cache_k_0", {1, 1, 640, 256}},
        {"kv_cache_v_0", {1, 1, 256, 640}}}},
      {"decode",
       {{"mask_global", {1, 1, 1, 641}},
        {"kv_cache_k_0", {1, 1, 640, 256}},
        {"kv_cache_v_0", {1, 1, 256, 640}}}},
  });
  std::string file_data = CreateTestLiteRTLM(
      "IT", "google/gemma-3-1b-it", {"tf_lite_prefill_decode"},
      /*llm_metadata_proto=*/nullptr, {tflite_model});

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ASSERT_TRUE(result_or->llm_capability.has_value());
  EXPECT_EQ(result_or->llm_capability->max_context_tokens, 640);
  EXPECT_FALSE(result_or->llm_capability->is_dynamic_context);
  EXPECT_FALSE(result_or->llm_capability->supports_draft_verification);
}

TEST(ModelInfoFileTest, GetModelInfo_DetectsDraftVerificationSignature) {
  std::string tflite_model = CreateLlmTFLiteModel({
      {"prefill_128",
       {{"mask_global", {1, 1, 128, 768}},
        {"kv_cache_k_0", {1, 1, 640, 256}},
        {"kv_cache_v_0", {1, 1, 256, 640}}}},
      {"decode",
       {{"mask_global", {1, 1, 1, 641}},
        {"kv_cache_k_0", {1, 1, 640, 256}},
        {"kv_cache_v_0", {1, 1, 256, 640}}}},
      {"verify_32",
       {{"mask_global", {1, 1, 32, 672}},
        {"kv_cache_k_0", {1, 1, 640, 256}},
        {"kv_cache_v_0", {1, 1, 256, 640}}}},
  });
  std::string file_data = CreateTestLiteRTLM(
      "IT", "google/gemma-3-1b-it", {"tf_lite_prefill_decode"},
      /*llm_metadata_proto=*/nullptr, {tflite_model});

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ASSERT_TRUE(result_or->llm_capability.has_value());
  EXPECT_TRUE(result_or->llm_capability->supports_draft_verification);

  std::ostringstream oss;
  oss << *result_or;
  EXPECT_THAT(oss.str(), ::testing::HasSubstr("Draft Verification:     YES"));
}

// Tests that without LlmMetadata max_num_tokens, a static graph whose KV cache
// is larger than the engine's default (4096) reports the default. Uses the
// k_cache_/v_cache_ KV-cache names.
TEST(ModelInfoFileTest, GetModelInfo_NoLlmMetadata_LargeStaticGraph) {
  std::string tflite_model = CreateLlmTFLiteModel({
      {"prefill_128",
       {{"mask", {1, 1, 128, 8192}},
        {"k_cache_0", {1, 1, 8192, 256}},
        {"v_cache_0", {1, 1, 256, 8192}}}},
  });
  std::string file_data = CreateTestLiteRTLM(
      "IT", "google/gemma-3-1b-it", {"tf_lite_prefill_decode"},
      /*llm_metadata_proto=*/nullptr, {tflite_model});

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ASSERT_TRUE(result_or->llm_capability.has_value());
  EXPECT_EQ(result_or->llm_capability->max_context_tokens, 4096);
  EXPECT_FALSE(result_or->llm_capability->is_dynamic_context);
}

// Tests that without LlmMetadata max_num_tokens, a dynamic graph reports the
// engine's default (4096), not its magic-number placeholder size.
TEST(ModelInfoFileTest, GetModelInfo_NoLlmMetadata_DynamicGraph) {
  std::string tflite_model = CreateLlmTFLiteModel({
      {"prefill_128",
       {{"mask", {1, 1, 128, 32003}}, {"kv_cache_k_0", {1, 1, 32003, 256}}}},
  });
  std::string file_data = CreateTestLiteRTLM(
      "IT", "google/gemma-3-1b-it", {"tf_lite_prefill_decode"},
      /*llm_metadata_proto=*/nullptr, {tflite_model});

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ASSERT_TRUE(result_or->llm_capability.has_value());
  EXPECT_EQ(result_or->llm_capability->max_context_tokens, 4096);
  EXPECT_TRUE(result_or->llm_capability->is_dynamic_context);
}

// Tests that dynamic (-1) KV-cache dimensions make the context dynamic, with
// LlmMetadata max_num_tokens as the default context size.
TEST(ModelInfoFileTest, GetModelInfo_DynamicShapes_DynamicContext) {
  proto::LlmMetadata proto_meta;
  proto_meta.set_max_num_tokens(8192);

  std::string tflite_model = CreateLlmTFLiteModel({
      {"prefill",
       {{"mask", {1, 1, 1, 1}, {1, 1, -1, -1}},
        {"kv_cache_k_0", {1, 2, 1, 64}, {1, 2, -1, 64}}}},
  });
  std::string file_data = CreateTestLiteRTLM(
      "IT", "google/gemma-3-1b-it", {"tf_lite_prefill_decode"}, &proto_meta,
      {tflite_model});

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ASSERT_TRUE(result_or->llm_capability.has_value());
  EXPECT_EQ(result_or->llm_capability->max_context_tokens, 8192);
  EXPECT_TRUE(result_or->llm_capability->is_dynamic_context);
}

// Tests a block-sparse indexer cache whose number of context blocks P
// (dimension 1 of `idx_block` inputs) is a magic number and whose mask is
// R * P tokens: the context is dynamic (resized by the engine), with
// LlmMetadata max_num_tokens as the default context size.
TEST(ModelInfoFileTest, GetModelInfo_IdxBlockMagicNumber_DynamicContext) {
  proto::LlmMetadata proto_meta;
  proto_meta.set_max_num_tokens(4096);

  // 65537 blocks of 4 tokens: 262148 tokens (not a prime number).
  std::string tflite_model = CreateLlmTFLiteModel({
      {"prefill_128",
       {{"mask", {1, 1, 128, 262148}},
        {"kv_cache_c_0", {1, 3, 8192}},
        {"kv_cache_k_3", {1, 262148, 256}},
        {"kv_cache_idx_block_k_3", {1, 65537, 128}},
        {"kv_cache_idx_ring_k_3", {1, 4, 128}}}},
  });
  std::string file_data = CreateTestLiteRTLM("IT", "Abc/abc_moe_30b_a4b",
                                             {"tf_lite_prefill_decode"},
                                             &proto_meta, {tflite_model});

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ASSERT_TRUE(result_or->llm_capability.has_value());
  EXPECT_EQ(result_or->llm_capability->max_context_tokens, 4096);
  EXPECT_TRUE(result_or->llm_capability->is_dynamic_context);
}

// Tests that an `idx_block` input does not make the context dynamic if its
// number of blocks is not a magic number, or the mask is not a multiple of it.
TEST(ModelInfoFileTest, GetModelInfo_IdxBlockWithoutMagicNumber_StaticContext) {
  for (const auto& [num_blocks, mask_length] :
       std::vector<std::pair<int32_t, int32_t>>{
           {65536, 262144},  // Not a prime number.
           {65537, 262144},  // Not a multiple of the prime number.
           {65537, 65537},   // A multiple of 1 is the mask magic number case.
           {7, 28},          // Primes below 11 are not magic numbers.
       }) {
    SCOPED_TRACE(absl::StrCat(num_blocks, " blocks, mask ", mask_length));
    std::string tflite_model = CreateLlmTFLiteModel({
        {"prefill_128",
         {{"mask", {1, 1, 128, mask_length}},
          {"kv_cache_k_3", {1, 4096, 256}},
          {"kv_cache_idx_block_k_3", {1, num_blocks, 128}}}},
    });
    std::string file_data = CreateTestLiteRTLM(
        "IT", "Abc/abc_moe_30b_a4b", {"tf_lite_prefill_decode"},
        /*llm_metadata_proto=*/nullptr, {tflite_model});

    std::istringstream stream(file_data, std::ios::binary);
    auto result_or = GetModelInfo(stream);
    ASSERT_OK(result_or);
    ASSERT_TRUE(result_or->llm_capability.has_value());
    // A prime mask length is itself a magic number.
    EXPECT_EQ(result_or->llm_capability->is_dynamic_context,
              mask_length == 65537);
  }
}

// Tests that an `idx_block` input is matched to the first mask input, as in
// SetIdxBlockIfPrime(), even if a later mask has a different length.
TEST(ModelInfoFileTest, GetModelInfo_IdxBlockMatchesFirstMask) {
  for (const auto& [first_mask, second_mask, expected_dynamic] :
       std::vector<std::tuple<int32_t, int32_t, bool>>{
           {262148, 4096, true},
           {4096, 262148, false},
       }) {
    SCOPED_TRACE(absl::StrCat("masks ", first_mask, ", ", second_mask));
    std::string tflite_model = CreateLlmTFLiteModel({
        {"prefill_128",
         {{"mask_global", {1, 1, 128, first_mask}},
          {"mask_local", {1, 1, 128, second_mask}},
          {"kv_cache_k_3", {1, 4096, 256}},
          {"kv_cache_idx_block_k_3", {1, 65537, 128}}}},
    });
    std::string file_data = CreateTestLiteRTLM(
        "IT", "Abc/abc_moe_30b_a4b", {"tf_lite_prefill_decode"},
        /*llm_metadata_proto=*/nullptr, {tflite_model});

    std::istringstream stream(file_data, std::ios::binary);
    auto result_or = GetModelInfo(stream);
    ASSERT_OK(result_or);
    ASSERT_TRUE(result_or->llm_capability.has_value());
    EXPECT_EQ(result_or->llm_capability->is_dynamic_context, expected_dynamic);
  }
}

// Tests that a magic-number `idx_block` input is kept even if a later
// `idx_block` input has a non-magic (e.g. placeholder) block count, as in
// SetIdxBlockIfPrime().
TEST(ModelInfoFileTest, GetModelInfo_IdxBlockKeepsMagicNumberInput) {
  for (const auto& [first_blocks, second_blocks] :
       std::vector<std::pair<int32_t, int32_t>>{
           {65537, 1},
           {1, 65537},
           {65537, 65536},
       }) {
    SCOPED_TRACE(absl::StrCat("blocks ", first_blocks, ", ", second_blocks));
    std::string tflite_model = CreateLlmTFLiteModel({
        {"prefill_128",
         {{"mask", {1, 1, 128, 262148}},
          {"kv_cache_k_3", {1, 4096, 256}},
          {"kv_cache_idx_block_k_3", {1, first_blocks, 128}},
          {"kv_cache_idx_block_k_7", {1, second_blocks, 128}}}},
    });
    std::string file_data = CreateTestLiteRTLM(
        "IT", "Abc/abc_moe_30b_a4b", {"tf_lite_prefill_decode"},
        /*llm_metadata_proto=*/nullptr, {tflite_model});

    std::istringstream stream(file_data, std::ios::binary);
    auto result_or = GetModelInfo(stream);
    ASSERT_OK(result_or);
    ASSERT_TRUE(result_or->llm_capability.has_value());
    EXPECT_TRUE(result_or->llm_capability->is_dynamic_context);
  }
}

// Tests that a magic-number `idx_block` input needs a mask of R * P tokens with
// R >= 2: without a mask input (R = 0) the context stays static.
TEST(ModelInfoFileTest, GetModelInfo_IdxBlockWithoutMask_StaticContext) {
  std::string tflite_model = CreateLlmTFLiteModel({
      {"prefill_128",
       {{"kv_cache_k_3", {1, 4096, 256}},
        {"kv_cache_idx_block_k_3", {1, 65537, 128}}}},
  });
  std::string file_data = CreateTestLiteRTLM(
      "IT", "Abc/abc_moe_30b_a4b", {"tf_lite_prefill_decode"},
      /*llm_metadata_proto=*/nullptr, {tflite_model});

  std::istringstream stream(file_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ASSERT_TRUE(result_or->llm_capability.has_value());
  EXPECT_FALSE(result_or->llm_capability->is_dynamic_context);
}

// Tests edge cases of `idx_block` inputs: a dynamic dimension makes the graph
// dynamic, a rank-1 tensor has no block count, an `idx_block` name with a
// KV-cache prefix is not a KV cache, and a zero-length first mask is still the
// mask the block count is matched to.
TEST(ModelInfoFileTest, GetModelInfo_IdxBlockEdgeCases) {
  struct TestCase {
    std::string name;
    std::vector<TestInputSpec> inputs;
    bool expected_dynamic;
    int expected_context_tokens;
  };
  for (const auto& test_case : std::vector<TestCase>{
           {"dynamic_dim",
            {{"mask", {1, 1, 128, 4096}},
             {"kv_cache_k_3", {1, 4096, 256}},
             {"kv_cache_idx_block_k_3", {1, 1, 128}, {1, -1, 128}}},
            true,
            4096},
           {"rank_1",
            {{"mask", {1, 1, 128, 262148}},
             {"kv_cache_k_3", {1, 4096, 256}},
             {"kv_cache_idx_block_k_3", {65537}}},
            false,
            4096},
           {"kv_cache_prefix_is_idx_block",
            {{"mask", {1, 1, 128, 262148}},
             {"kv_cache_k_3", {1, 4096, 256}},
             {"kv_cache_k_idx_block_3", {1, 65537, 128}}},
            true,
            4096},
           {"kv_cache_prefix_not_kv_cache",
            {{"mask", {1, 1, 128, 1024}},
             {"kv_cache_k_3", {1, 1024, 256}},
             {"kv_cache_k_idx_block_3", {1, 65537, 128}}},
            false,
            1024},
           {"zero_first_mask",
            {{"mask_a", {1, 1, 128, 0}},
             {"mask_b", {1, 1, 128, 262148}},
             {"kv_cache_k_3", {1, 4096, 256}},
             {"kv_cache_idx_block_k_3", {1, 65537, 128}}},
            false,
            4096},
       }) {
    SCOPED_TRACE(test_case.name);
    std::string tflite_model =
        CreateLlmTFLiteModel({{"prefill_128", test_case.inputs}});
    std::string file_data = CreateTestLiteRTLM(
        "IT", "Abc/abc_moe_30b_a4b", {"tf_lite_prefill_decode"},
        /*llm_metadata_proto=*/nullptr, {tflite_model});

    std::istringstream stream(file_data, std::ios::binary);
    auto result_or = GetModelInfo(stream);
    ASSERT_OK(result_or);
    ASSERT_TRUE(result_or->llm_capability.has_value());
    EXPECT_EQ(result_or->llm_capability->is_dynamic_context,
              test_case.expected_dynamic);
    EXPECT_EQ(result_or->llm_capability->max_context_tokens,
              test_case.expected_context_tokens);
  }
}

TEST(ModelInfoFileTest, GetModelInfo_DetectsNpuFromRawBufferFallbackScan) {
  // Create a raw payload that is not a valid TFLite flatbuffer, but contains
  // the LiteRtStamp magic window and length prefix.
  std::string raw_payload(5000, 'x');
  size_t stamp_marker_pos = 2000;
  std::string marker = "LiteRtStamp";
  std::memcpy(&raw_payload[stamp_marker_pos], marker.data(), marker.size());

  size_t prefix_pos = stamp_marker_pos + 50;
  static constexpr char kLenPrefix[4] = {'\xfa', '\x00', '\x00', '\x00'};
  std::memcpy(&raw_payload[prefix_pos], kLenPrefix, 4);

  std::vector<char> stamp_data(250, 0);
  std::string mfg = "Qualcomm";
  std::string model = "SM8850";
  gtl::c_memcpy(stamp_data, mfg);
  gtl::c_memcpy(absl::MakeSpan(stamp_data).subspan(125), model);
  std::memcpy(&raw_payload[prefix_pos + 4], stamp_data.data(), 250);

  std::string litertlm_data = CreateTestLiteRTLMWithConfigs(
      "gemma", "gemma4",
      {{.model_type = "tf_lite_prefill_decode", .backend_constraint = "npu"},
       {.model_type = "tf_lite_aux", .payload = raw_payload}});
  std::stringstream stream(litertlm_data);
  auto cap_or = GetModelInfo(stream);
  ASSERT_OK(cap_or.status());
  const auto& llm = *cap_or->llm_capability;
  EXPECT_TRUE(llm.text_supported_backends.npu);
  EXPECT_EQ(llm.text_supported_backends.npu_brand, NpuBrand::kQualcomm);
  EXPECT_EQ(llm.text_supported_backends.soc_name, "SM8850");
}

TEST(ModelInfoFileTest,
     GetModelInfo_UnrecognizedModelType_TreatedAsMainTfliteFallback) {
  std::string litertlm_data = CreateTestLiteRTLMWithConfigs(
      /*model_class=*/"", /*tf_hub_model_id=*/"",
      {{.model_type = "custom_graph",
        .backend_constraint = "cpu",
        .payload = "payload"}});
  std::stringstream stream(litertlm_data);
  auto cap_or = GetModelInfo(stream);
  ASSERT_OK(cap_or.status());
  EXPECT_TRUE(cap_or->llm_capability.has_value());
}

TEST(ModelInfoFileTest, GetModelInfo_EmbeddingModel_TextOnly_GenericModel) {
  proto::EmbeddingMetadata embed_meta;
  embed_meta.mutable_embedding_model_type()->mutable_generic_model();

  std::string encoder_model =
      CreateMinimalEmbeddingTFLiteModel(/*embedding_dim=*/768,
                                        /*input_lengths=*/{128, 256, 512});

  std::string litertlm_data = CreateTestLiteRTLMWithConfigs(
      /*model_class=*/"EMBEDDING", /*tf_hub_model_id=*/"google/embedding-v1",
      {{.model_type = "tf_lite_text_encoder", .payload = encoder_model}},
      /*llm_metadata_proto=*/nullptr,
      /*extra_system_entries=*/{}, &embed_meta);

  std::istringstream stream(litertlm_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);

  EXPECT_FALSE(result.llm_capability.has_value());
  ASSERT_TRUE(result.embedding_capability.has_value());

  const auto& embed = *result.embedding_capability;
  EXPECT_EQ(embed.embedding_dimension, 768);
  EXPECT_EQ(embed.max_context_tokens, 512);
  ASSERT_TRUE(embed.supported_signature_lengths.has_value());
  EXPECT_THAT(*embed.supported_signature_lengths,
              ::testing::ElementsAre(128, 256, 512));

  EXPECT_TRUE(embed.input_modalities.text);
  EXPECT_FALSE(embed.input_modalities.vision);
  EXPECT_FALSE(embed.input_modalities.audio);
  EXPECT_FALSE(embed.input_modalities.video);

  EXPECT_TRUE(embed.text_supported_backends.cpu);
  EXPECT_TRUE(embed.text_supported_backends.gpu);
  EXPECT_FALSE(embed.text_supported_backends.npu);
  EXPECT_EQ(embed.text_supported_backends.default_backend, BackendType::kCpu);
}

TEST(ModelInfoFileTest, GetModelInfo_EmbeddingModel_Multimodal) {
  proto::EmbeddingMetadata embed_meta;
  embed_meta.set_min_runtime_version("0.12.0");
  auto* gemma_v2 =
      embed_meta.mutable_embedding_model_type()->mutable_embedding_gemma_v2();
  gemma_v2->set_max_num_patches(2520);
  gemma_v2->set_pooling_kernel_size(3);

  std::string encoder_model =
      CreateMinimalEmbeddingTFLiteModel(/*embedding_dim=*/256,
                                        /*input_lengths=*/{256});
  std::string vision_model = CreateMinimalTFLiteModel({280});
  std::string aux_payload = CreateMockNpuTfliteModel("qnn_partition_0");

  std::string litertlm_data = CreateTestLiteRTLMWithConfigs(
      /*model_class=*/"EMBEDDING",
      /*tf_hub_model_id=*/"google/embedding-multimodal-256",
      {
          {.model_type = "tf_lite_text_encoder",
           .backend_constraint = "cpu",
           .payload = encoder_model},
          {.model_type = "tf_lite_vision_encoder",
           .backend_constraint = "gpu",
           .payload = vision_model},
          {.model_type = "tf_lite_audio_encoder_hw",
           .backend_constraint = "npu",
           .payload = std::string(100, '\0')},
          {.model_type = "tf_lite_aux", .payload = aux_payload},
      },
      /*llm_metadata_proto=*/nullptr,
      /*extra_system_entries=*/{}, &embed_meta);

  std::istringstream stream(litertlm_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);

  EXPECT_FALSE(result.llm_capability.has_value());
  ASSERT_TRUE(result.embedding_capability.has_value());

  const auto& embed = *result.embedding_capability;
  EXPECT_EQ(embed.embedding_dimension, 256);
  EXPECT_EQ(embed.max_context_tokens, 256);
  EXPECT_EQ(embed.max_vision_token_budget, 280);
  ASSERT_TRUE(embed.vision_signature_selection.has_value());
  EXPECT_THAT(*embed.vision_signature_selection, ::testing::ElementsAre(280));
  EXPECT_EQ(embed.min_runtime_version, "0.12.0");
  ASSERT_TRUE(embed.supported_signature_lengths.has_value());
  EXPECT_THAT(*embed.supported_signature_lengths, ::testing::ElementsAre(256));

  EXPECT_TRUE(embed.input_modalities.text);
  EXPECT_TRUE(embed.input_modalities.vision);
  EXPECT_TRUE(embed.input_modalities.audio);

  // Text backend
  EXPECT_TRUE(embed.text_supported_backends.cpu);
  EXPECT_FALSE(embed.text_supported_backends.gpu);
  EXPECT_TRUE(embed.text_supported_backends.npu);
  EXPECT_EQ(embed.text_supported_backends.npu_brand, NpuBrand::kQualcomm);
  EXPECT_EQ(embed.text_supported_backends.default_backend, BackendType::kCpu);

  // Vision backend
  EXPECT_FALSE(embed.vision_supported_backends.cpu);
  EXPECT_TRUE(embed.vision_supported_backends.gpu);
  EXPECT_FALSE(embed.vision_supported_backends.npu);
  EXPECT_EQ(embed.vision_supported_backends.default_backend, BackendType::kGpu);

  // Audio backend
  EXPECT_FALSE(embed.audio_supported_backends.cpu);
  EXPECT_FALSE(embed.audio_supported_backends.gpu);
  EXPECT_TRUE(embed.audio_supported_backends.npu);
  EXPECT_EQ(embed.audio_supported_backends.npu_brand, NpuBrand::kQualcomm);
  EXPECT_EQ(embed.audio_supported_backends.default_backend, BackendType::kNpu);
}

TEST(ModelInfoFileTest, GetModelInfo_EmbeddingModel_WithNpuStamp) {
  std::string encoder_model =
      CreateMinimalEmbeddingTFLiteModel(/*embedding_dim=*/3072,
                                        /*input_lengths=*/{1024});
  std::string aux_payload = CreateMockNpuTfliteModelWithStamp(
      "dispatch_op_0", "Qualcomm", "SM8850");

  std::string litertlm_data = CreateTestLiteRTLMWithConfigs(
      /*model_class=*/"EMBEDDING",
      /*tf_hub_model_id=*/"google/embedding-npu-3b",
      {
          {.model_type = "tf_lite_text_encoder",
           .backend_constraint = "npu",
           .payload = encoder_model},
          {.model_type = "tf_lite_aux", .payload = aux_payload},
      });

  std::istringstream stream(litertlm_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  ASSERT_OK(result_or);
  ModelInfo result = std::move(*result_or);

  ASSERT_TRUE(result.embedding_capability.has_value());
  const auto& embed = *result.embedding_capability;
  EXPECT_EQ(embed.embedding_dimension, 3072);
  EXPECT_EQ(embed.max_context_tokens, 1024);
  EXPECT_EQ(embed.max_vision_token_budget, -1);
  EXPECT_TRUE(embed.text_supported_backends.npu);
  EXPECT_EQ(embed.text_supported_backends.npu_brand, NpuBrand::kQualcomm);
  EXPECT_EQ(embed.text_supported_backends.soc_name, "SM8850");
  EXPECT_EQ(embed.text_supported_backends.default_backend, BackendType::kNpu);
}

TEST(ModelInfoFileTest, GetModelInfo_EmbeddingModel_StreamFormatting) {
  EmbeddingInferenceCapability embed_cap;
  embed_cap.embedding_dimension = 768;
  embed_cap.max_context_tokens = 512;
  embed_cap.max_vision_token_budget = 280;
  embed_cap.min_runtime_version = "0.12.0";
  embed_cap.supported_signature_lengths = std::vector<int>{128, 256, 512};
  embed_cap.vision_signature_selection = std::vector<int>{140, 280};
  embed_cap.input_modalities.text = true;
  embed_cap.input_modalities.vision = true;
  embed_cap.input_modalities.audio = true;
  embed_cap.input_modalities.video = true;
  embed_cap.text_supported_backends.cpu = true;
  embed_cap.text_supported_backends.gpu = true;
  embed_cap.text_supported_backends.default_backend = BackendType::kCpu;
  embed_cap.text_supported_backends.preferred_backends = {BackendType::kCpu,
                                                          BackendType::kGpu};
  embed_cap.vision_supported_backends.gpu = true;
  embed_cap.vision_supported_backends.default_backend = BackendType::kGpu;
  embed_cap.vision_supported_backends.preferred_backends = {BackendType::kGpu};
  embed_cap.audio_supported_backends.cpu = true;
  embed_cap.audio_supported_backends.default_backend = BackendType::kCpu;
  embed_cap.audio_supported_backends.preferred_backends = {BackendType::kCpu};
  embed_cap.video_supported_backends.gpu = true;
  embed_cap.video_supported_backends.default_backend = BackendType::kGpu;
  embed_cap.video_supported_backends.preferred_backends = {BackendType::kGpu};

  ModelInfo info;
  info.embedding_capability = embed_cap;

  std::ostringstream ss;
  ss << info;
  std::string output = ss.str();

  EXPECT_THAT(output, ::testing::HasSubstr("[Embedding Model Info]"));
  EXPECT_THAT(output, ::testing::HasSubstr("Embedding Dimension:    768"));
  EXPECT_THAT(output, ::testing::HasSubstr("Max Context Tokens:     512"));
  EXPECT_THAT(output, ::testing::HasSubstr("Max Vision Token Budget: 280"));
  EXPECT_THAT(
      output,
      ::testing::HasSubstr("Text Signature Selection: [128, 256, 512]"));
  EXPECT_THAT(output,
              ::testing::HasSubstr("Vision Signature Selection: [140, 280]"));
  EXPECT_THAT(output, ::testing::HasSubstr("Min Runtime Version:    0.12.0"));
  EXPECT_THAT(
      output,
      ::testing::HasSubstr("Input Modalities:       Text Vision Audio Video"));
  EXPECT_THAT(
      output,
      ::testing::HasSubstr("Text Backends:          CPU GPU (Default: CPU)"));
  EXPECT_THAT(output, ::testing::HasSubstr(
                          "Vision Backends:        GPU (Default: GPU)"));
  EXPECT_THAT(output, ::testing::HasSubstr(
                          "Audio Backends:         CPU (Default: CPU)"));
  EXPECT_THAT(output, ::testing::HasSubstr(
                          "Video Backends:         GPU (Default: GPU)"));
}

TEST(ModelInfoFileTest,
     GetModelInfo_EmbeddingModel_CorruptEncoder_ReturnsError) {
  std::string litertlm_data = CreateTestLiteRTLMWithConfigs(
      /*model_class=*/"EMBEDDING", /*tf_hub_model_id=*/"",
      {{.model_type = "tf_lite_text_encoder",
        .payload = "corrupt_data_not_a_flatbuffer"}});

  std::istringstream stream(litertlm_data, std::ios::binary);
  auto result_or = GetModelInfo(stream);
  EXPECT_THAT(result_or, StatusIs(absl::StatusCode::kInternal));
}

// Tests that reading from a file path, which memory-maps aligned sections and
// copies the others, gives the same result as reading from a stream.
TEST(ModelInfoFileTest, GetModelInfo_FromPath_MatchesStream) {
  // The vision encoder begins on a 16 KB boundary and is memory-mapped. The
  // odd-sized audio adapter leaves the vision adapter unaligned, so it is
  // copied.
  std::string file_data = CreateTestLiteRTLMWithConfigs(
      "IT", "google/gemma-4-e2b-it",
      {{.model_type = "tf_lite_vision_encoder",
        .payload = CreateMinimalTFLiteModel({256, 280})},
       {.model_type = "tf_lite_audio_adapter", .payload = std::string(101, 0)},
       {.model_type = "tf_lite_vision_encoder",
        .payload = CreateMinimalTFLiteModel({140})}});
  const std::string path = ::testing::TempDir() + "/model_info_test.litertlm";
  std::ofstream(path, std::ios::binary)
      .write(file_data.data(), file_data.size());

  std::istringstream stream(file_data, std::ios::binary);
  auto from_stream = GetModelInfo(stream);
  ASSERT_OK(from_stream);
  auto from_path = GetModelInfo(path);
  ASSERT_OK(from_path);

  ASSERT_TRUE(from_path->llm_capability.has_value());
  EXPECT_THAT(from_path->llm_capability->vision_signature_selection,
              ::testing::Optional(::testing::ElementsAre(140, 256, 280)));
  std::ostringstream expected, actual;
  expected << *from_stream;
  actual << *from_path;
  EXPECT_EQ(actual.str(), expected.str());
}

// Tests that a section that is memory-mapped is read from where it begins in
// the file, also when the platform cannot start a mapping at that offset.
TEST(ModelInfoFileTest,
     GetModelInfo_FromPath_ReadsSectionThatIsNotPageAligned) {
  // The audio adapter begins on a 16 KB boundary, so the vision encoder begins
  // 112 bytes after it: at a multiple of 16 bytes, but not of the page size.
  std::string file_data = CreateTestLiteRTLMWithConfigs(
      "IT", "google/gemma-4-e2b-it",
      {{.model_type = "tf_lite_audio_adapter", .payload = std::string(112, 0)},
       {.model_type = "tf_lite_vision_encoder",
        .payload = CreateMinimalTFLiteModel({256, 280})}});
  const std::string path =
      ::testing::TempDir() + "/model_info_test_not_page_aligned.litertlm";
  std::ofstream(path, std::ios::binary)
      .write(file_data.data(), file_data.size());

  auto from_path = GetModelInfo(path);
  ASSERT_OK(from_path);
  ASSERT_TRUE(from_path->llm_capability.has_value());
  EXPECT_THAT(from_path->llm_capability->vision_signature_selection,
              ::testing::Optional(::testing::ElementsAre(256, 280)));
}

// Size of the TFLite section in ModelInfoLargeSectionTest: over 2 GiB, the most
// a FlatBuffer can address. Models that large store their weights after the
// FlatBuffer.
constexpr uint64_t kLargeSectionSize = uint64_t{3} << 30;

// Writes `file_data` to `path` and extends the file with a hole to `file_size`
// bytes.
std::error_code WriteFileWithHole(const std::string& path,
                                  const std::string& file_data,
                                  uint64_t file_size) {
  std::ofstream(path, std::ios::binary)
      .write(file_data.data(), file_data.size());
  std::error_code error;
  std::filesystem::resize_file(path, file_size, error);
  return error;
}

// Tests files whose only section is a TFLite model of kLargeSectionSize bytes.
// Only the leading bytes of the section, which hold the graph, are written; the
// rest of the file is a hole. The section begins on a 16 KB boundary, so it is
// memory-mapped and only the pages that are read are loaded.
class ModelInfoLargeSectionTest : public ::testing::Test {
 protected:
  void SetUp() override {
#ifdef _WIN32
    GTEST_SKIP() << "NTFS allocates disk space for holes in non-sparse files.";
#endif
  }
};

// Tests that a vision encoder section over 2 GiB is read only in its leading
// bytes, which hold the graph.
TEST_F(ModelInfoLargeSectionTest, GetModelInfo_VisionSection_ReadsGraph) {
  const std::string vision_model = CreateMinimalTFLiteModel({256, 280});
  const std::string file_data =
      CreateTestLiteRTLMWithConfigs("IT", "google/gemma-4-e2b-it",
                                    {{.model_type = "tf_lite_vision_encoder",
                                      .payload = vision_model,
                                      .size = kLargeSectionSize}});
  const std::string path =
      ::testing::TempDir() + "/model_info_test_large_vision.litertlm";
  std::error_code error = WriteFileWithHole(
      path, file_data,
      file_data.size() - vision_model.size() + kLargeSectionSize);
  ASSERT_FALSE(error) << error.message();

  auto info = GetModelInfo(path);
  std::filesystem::remove(path, error);
  ASSERT_OK(info);
  ASSERT_TRUE(info->llm_capability.has_value());
  EXPECT_THAT(info->llm_capability->vision_signature_selection,
              ::testing::Optional(::testing::ElementsAre(256, 280)));
}

// Tests that a vision encoder section over 2 GiB that ends past the end of the
// file is rejected, although the file holds its graph.
TEST_F(ModelInfoLargeSectionTest,
       GetModelInfo_VisionSectionPastEndOfFile_ReturnsError) {
  const std::string vision_model = CreateMinimalTFLiteModel({256, 280});
  const std::string file_data =
      CreateTestLiteRTLMWithConfigs("IT", "google/gemma-4-e2b-it",
                                    {{.model_type = "tf_lite_vision_encoder",
                                      .payload = vision_model,
                                      .size = kLargeSectionSize}});
  const std::string path =
      ::testing::TempDir() + "/model_info_test_truncated_vision.litertlm";
  std::error_code error = WriteFileWithHole(
      path, file_data,
      file_data.size() - vision_model.size() + kLargeSectionSize - 1);
  ASSERT_FALSE(error) << error.message();

  auto info = GetModelInfo(path);
  std::filesystem::remove(path, error);
  EXPECT_THAT(info, StatusIs(absl::StatusCode::kInternal));
}

// Tests that an embedding encoder section over 2 GiB is read only in its
// leading bytes, which hold the graph.
TEST_F(ModelInfoLargeSectionTest, GetModelInfo_EmbeddingEncoder_ReadsGraph) {
  const std::string encoder_model = CreateMinimalEmbeddingTFLiteModel(
      /*embedding_dim=*/768, /*input_lengths=*/{128, 256});
  const std::string file_data = CreateTestLiteRTLMWithConfigs(
      /*model_class=*/"EMBEDDING", /*tf_hub_model_id=*/"",
      {{.model_type = "tf_lite_text_encoder",
        .payload = encoder_model,
        .size = kLargeSectionSize}});
  const std::string path =
      ::testing::TempDir() + "/model_info_test_large_encoder.litertlm";
  std::error_code error = WriteFileWithHole(
      path, file_data,
      file_data.size() - encoder_model.size() + kLargeSectionSize);
  ASSERT_FALSE(error) << error.message();

  auto info = GetModelInfo(path);
  std::filesystem::remove(path, error);
  ASSERT_OK(info);
  ASSERT_TRUE(info->embedding_capability.has_value());
  EXPECT_EQ(info->embedding_capability->embedding_dimension, 768);
  EXPECT_THAT(info->embedding_capability->supported_signature_lengths,
              ::testing::Optional(::testing::ElementsAre(128, 256)));
}

}  // namespace
}  // namespace litert::lm::schema::model_info

