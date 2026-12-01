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

#include "omni/base/model_utils.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_common.h"  // from @litert
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_options.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/cc/litert_tensor_buffer_types.h"  // from @litert
#include "litert/cc/options/litert_cpu_options.h"  // from @litert
#if !defined(LITERT_DISABLE_NPU)
#include "litert/cc/options/litert_google_tensor_options.h"  // from @litert
#include "litert/cc/options/litert_qualcomm_options.h"  // from @litert
#endif  // !defined(LITERT_DISABLE_NPU)
#include "omni/base/model_cache.h"
#include "omni/base/model_resources.h"
#include "omni/omni_engine.h"
#include "omni/testing/test_bundle_utils.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/speech2text_metadata.pb.h"
#include "runtime/proto/text2image_metadata.pb.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/delegates/xnnpack/xnnpack_delegate.h"  // from @litert
#include "tflite/schema/schema_generated.h"  // from @litert

namespace litert::omni {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;

TEST(ModelUtilsTest, ResolveLitertLmPathFromFileAndDirectory) {
  std::filesystem::path temp_dir =
      std::filesystem::path(::testing::TempDir()) / "resolve_litertlm_test";
  std::filesystem::create_directories(temp_dir);
  EXPECT_EQ(ResolveLitertLmPath(temp_dir.string()), "");
  EXPECT_EQ(ResolveLitertLmPath("/non/existent/path"), "");

  std::filesystem::path model_file = temp_dir / "test_model.litertlm";
  {
    std::ofstream out(model_file);
    out << "dummy";
  }
  EXPECT_EQ(ResolveLitertLmPath(model_file.string()), model_file.string());
  EXPECT_EQ(ResolveLitertLmPath(temp_dir.string()), model_file.string());
  std::filesystem::remove_all(temp_dir);
}

TEST(ModelUtilsTest, CheckFileReadableNonExistent) {
  EXPECT_THAT(CheckFileReadable("/non/existent/file.bin"),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(ModelUtilsTest, LoadFileNonExistent) {
  EXPECT_THAT(LoadFile("/non/existent/dir", "model.tflite"),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(ModelUtilsTest, CreateCompiledModelNonExistent) {
  auto env_expected = Environment::Create({});
  if (env_expected.HasValue()) {
    ModelOptions options;
    options.model_dir = "/non/existent/dir";
    EXPECT_THAT(CreateCompiledModel(*env_expected, options, "model.tflite"),
                StatusIs(absl::StatusCode::kNotFound));
  }
}

TEST(ModelUtilsTest, CreateCompiledModelConfiguresModelCaches) {
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());
  const std::filesystem::path root =
      std::filesystem::path(::testing::TempDir()) / "model_utils_cache_test";
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);
  std::ofstream((root / "model.tflite").string()) << "dummy";
  std::ofstream((root / "bundle.litertlm").string()) << "dummy";

  // Unwritable explicit cache_dir fails before model compilation.
  ModelOptions bad_cache{.model_dir = root.string(),
                         .cache_dir = "/non/existent/cache/dir"};
  EXPECT_THAT(CreateCompiledModel(*env, bad_cache, "model.tflite"),
              StatusIs(absl::StatusCode::kPermissionDenied));
  EXPECT_THAT(
      CreateCompiledModelFromBuffer(*env, bad_cache, "dummy", "kokoro_vocoder"),
      StatusIs(absl::StatusCode::kPermissionDenied));

  // Writable cache_dir cleans stale CPU and GPU caches of the same model.
  std::ofstream((root / "model.tflite_1_2.xnnpack_cache").string()) << "x";
  std::ofstream(
      (root / "kokoro_vocoder_1_2_mldrift_program_cache.bin").string())
      << "x";
  ModelOptions cpu_opts{.model_dir = root.string(),
                        .cache_dir = root.string(),
                        .backend = lm::Backend::CPU};
  EXPECT_FALSE(CreateCompiledModel(*env, cpu_opts, "model.tflite").ok());
  EXPECT_FALSE(
      std::filesystem::exists(root / "model.tflite_1_2.xnnpack_cache"));

  ModelOptions gpu_opts{.model_dir = root.string(),
                        .cache_dir = root.string(),
                        .backend = lm::Backend::GPU};
  EXPECT_FALSE(
      CreateCompiledModelFromBuffer(*env, gpu_opts, "dummy", "kokoro_vocoder")
          .ok());
  EXPECT_FALSE(std::filesystem::exists(
      root / "kokoro_vocoder_1_2_mldrift_program_cache.bin"));
  EXPECT_FALSE(CreateLmRunner(*env, cpu_opts, "bundle.litertlm").ok());
  EXPECT_FALSE(CreateLmEngineRunner(*env, cpu_opts, "bundle.litertlm").ok());
  std::filesystem::remove_all(root);
}

TEST(ModelUtilsTest, CreateCompilationOptionsConfiguresNpu) {
  ModelOptions options{
      .cache_dir = std::string(kNoCacheDir),
      .backend = lm::Backend::NPU,
  };
  ASSERT_OK_AND_ASSIGN(
      Options comp_options,
      CreateCompilationOptions(options, "test_model", /*model_path=*/""));
  auto accelerators = comp_options.GetHardwareAccelerators();
  ASSERT_TRUE(accelerators.HasValue());
  EXPECT_NE(*accelerators & static_cast<int>(HwAccelerators::kNpu), 0);
  EXPECT_EQ(*accelerators, (HwAccelerators::kNpu | HwAccelerators::kCpu).value);
#if !defined(LITERT_DISABLE_NPU)
  auto qualcomm_options = comp_options.GetOptions<qualcomm::QualcommOptions>();
  ASSERT_TRUE(qualcomm_options.HasValue());
  EXPECT_EQ(qualcomm_options->GetHtpPerformanceMode(),
            qualcomm::QualcommOptions::HtpPerformanceMode::kBurst);
  EXPECT_EQ(qualcomm_options->GetHtpPerfCtrlMode(),
            qualcomm::QualcommOptions::HtpPerfCtrlMode::kManual);
  auto google_tensor_options =
      comp_options.GetOptions<google_tensor::GoogleTensorOptions>();
  ASSERT_TRUE(google_tensor_options.HasValue());
  EXPECT_EQ(google_tensor_options->GetPerformanceMode(),
            google_tensor::GoogleTensorOptions::PerformanceMode::kBurst);
#endif  // !defined(LITERT_DISABLE_NPU)
}

TEST(ModelUtilsTest, CreateExecutorInputsWithText) {
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());
  RankedTensorType type(ElementType::Int32, Layout(Dimensions({1, 4})));
  auto buffer = TensorBuffer::CreateManaged(*env, TensorBufferType::kHostMemory,
                                            type, 4 * sizeof(int32_t));
  ASSERT_TRUE(buffer.HasValue());

  auto inputs = CreateExecutorInputsWithText(*buffer);
  ASSERT_THAT(inputs, IsOk());
  EXPECT_THAT(inputs->GetTextDataPtr(), IsOk());
}

TEST(ModelUtilsTest, CreateExecutorInputsWithAudio) {
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());
  RankedTensorType type(ElementType::Float32, Layout(Dimensions({1, 1024})));
  auto buffer = TensorBuffer::CreateManaged(*env, TensorBufferType::kHostMemory,
                                            type, 1024 * sizeof(float));
  ASSERT_TRUE(buffer.HasValue());

  auto inputs = CreateExecutorInputsWithAudio(*buffer);
  ASSERT_THAT(inputs, IsOk());
  EXPECT_THAT(inputs->GetAudioDataPtr(), IsOk());
}

TEST(ModelUtilsTest, CreateExecutorInputsWithVision) {
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());
  RankedTensorType type(ElementType::Float32, Layout(Dimensions({1, 512})));
  auto buffer = TensorBuffer::CreateManaged(*env, TensorBufferType::kHostMemory,
                                            type, 512 * sizeof(float));
  ASSERT_TRUE(buffer.HasValue());

  auto inputs = CreateExecutorInputsWithVision(*buffer);
  ASSERT_THAT(inputs, IsOk());
  EXPECT_THAT(inputs->GetVisionDataPtr(), IsOk());
}

TEST(ModelUtilsTest, CreateCompiledModelForStatefulRunnerCpuNonExistent) {
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());
  ModelOptions options;
  options.model_dir = "/non/existent/dir";
  options.backend = lm::Backend::CPU;
  EXPECT_THAT(CreateCompiledModelForStatefulRunner(
                  *env, options, "model.tflite",
                  /*signature_name=*/"", /*num_non_state_inputs=*/1,
                  /*num_non_state_outputs=*/1),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(ModelUtilsTest, CreateCompiledModelForStatefulRunnerGpuNonExistent) {
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());
  ModelOptions options;
  options.model_dir = "/non/existent/dir";
  options.backend = lm::Backend::GPU;
  EXPECT_THAT(CreateCompiledModelForStatefulRunner(
                  *env, options, "model.tflite",
                  /*signature_name=*/"", /*num_non_state_inputs=*/1,
                  /*num_non_state_outputs=*/1),
              StatusIs(absl::StatusCode::kNotFound));
}

TEST(ModelUtilsTest, ModelOptionsExternalTensorPatterns) {
  ModelOptions options;
  EXPECT_TRUE(options.external_tensor_patterns.empty());
  options.external_tensor_patterns.push_back("kv_cache_");
  EXPECT_EQ(options.external_tensor_patterns.size(), 1);
  EXPECT_EQ(options.external_tensor_patterns[0], "kv_cache_");
}

TEST(ModelUtilsTest, CreateLmEngineRunnerNonExistent) {
  auto env_expected = Environment::Create({});
  if (env_expected.HasValue()) {
    ModelOptions options;
    options.model_dir = "/non/existent/dir";
    EXPECT_THAT(CreateLmEngineRunner(*env_expected, options, "model.litertlm"),
                StatusIs(absl::StatusCode::kNotFound));
  }
}

TEST(ModelUtilsTest, ParseOmniBackend) {
  auto cpu = ParseOmniBackend("cpu");
  ASSERT_THAT(cpu, IsOk());
  EXPECT_EQ(*cpu, OmniEngine::Settings::Backend::kCpu);

  auto gpu = ParseOmniBackend("GPU");
  ASSERT_THAT(gpu, IsOk());
  EXPECT_EQ(*gpu, OmniEngine::Settings::Backend::kGpu);

  auto npu = ParseOmniBackend("Npu");
  ASSERT_THAT(npu, IsOk());
  EXPECT_EQ(*npu, OmniEngine::Settings::Backend::kNpu);

  EXPECT_THAT(ParseOmniBackend("unknown"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ModelUtilsTest, ToLmModelOptionsMapsEngineSettings) {
  OmniEngine::Settings settings{
      .backend = OmniEngine::Settings::Backend::kGpu,
      .cache_dir = "/tmp/custom_cache",
      .num_threads = 6,
  };
  ModelOptions opts = ToLmModelOptions(settings);
  EXPECT_EQ(opts.backend, lm::Backend::GPU);
  EXPECT_EQ(opts.cache_dir, "/tmp/custom_cache");
  EXPECT_EQ(opts.num_threads, 6);
  EXPECT_FALSE(opts.force_fp32_on_gpu);

  settings.backend = OmniEngine::Settings::Backend::kNpu;
  settings.cache_dir.clear();
  settings.litert_dispatch_lib_dir = "/custom/dispatch/dir";
  settings.num_threads = 0;
  settings.force_fp32_on_gpu = true;
  opts = ToLmModelOptions(settings);
  EXPECT_EQ(opts.backend, lm::Backend::NPU);
  EXPECT_EQ(opts.cache_dir, ":nocache");
  EXPECT_EQ(opts.litert_dispatch_lib_dir, "/custom/dispatch/dir");
  EXPECT_EQ(opts.num_threads, 4);
  EXPECT_TRUE(opts.force_fp32_on_gpu);
}

TEST(ModelUtilsTest, CreateTokenizerReturnsInvalidArgumentWhenMissing) {
  EXPECT_THAT(CreateTokenizer(/*resources=*/nullptr, /*tokenizer_path=*/""),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ModelUtilsTest, CreateCompiledModelFromEngineSettingsNonExistent) {
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());
  auto options = Options::Create();
  ASSERT_TRUE(options.HasValue());
  OmniEngine::Settings settings{
      .model_path = "/non/existent/model.tflite",
  };
  EXPECT_THAT(CreateCompiledModel(
                  settings, *env, *options, /*lm_resources=*/nullptr,
                  lm::proto::Speech2TextMetadata::TF_LITE_ENCODER_DECODER),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(
      CreateCompiledModel(settings, *env, *options,
                          /*lm_resources=*/nullptr,
                          lm::proto::LlmMetadata::TF_LITE_AUDIO_ENCODER_HW),
      StatusIs(absl::StatusCode::kNotFound));
}

TEST(ModelUtilsTest, SignatureLookupAndArgIndexResolution) {
  const std::string tflite_bytes = BuildMultiSignatureTfliteModelBuffer({
      TestSignatureSpec{
          .key = "encode",
          .inputs =
              {{"serving_default_args_0:0", {1, 2}, tflite::TensorType_FLOAT32},
               {"positions", {1}, tflite::TensorType_INT32}},
          .outputs = {{"enc_out", {1, 2}, tflite::TensorType_FLOAT32}},
      },
      TestSignatureSpec{
          .key = "decode",
          .inputs = {{"token", {1, 1}, tflite::TensorType_INT32}},
          .outputs = {{"logits", {1, 4}, tflite::TensorType_FLOAT32}},
      },
      TestSignatureSpec{
          .key = "reordered",
          .inputs =
              {{"positions", {1}, tflite::TensorType_INT32},
               {"serving_default_args_0:0", {1, 2}, tflite::TensorType_FLOAT32},
               {"args_1", {1, 2}, tflite::TensorType_FLOAT32},
               {"call_args_2", {1, 2}, tflite::TensorType_FLOAT32}},
          .outputs = {{"out", {1, 2}, tflite::TensorType_FLOAT32}},
      },
  });
  auto env = Environment::Create({});
  ASSERT_TRUE(env.HasValue());
  ASSERT_OK_AND_ASSIGN(auto model, CompileTestCpuModel(*env, tflite_bytes));

  EXPECT_TRUE(HasSignature(model, "encode"));
  EXPECT_TRUE(HasSignature(model, "decode"));
  EXPECT_FALSE(HasSignature(model, "missing"));
  EXPECT_FALSE(HasSignature(model, ""));

  size_t arg0_idx = 99;
  size_t pos_idx = 99;
  size_t opt_idx = 99;
  size_t opt_no_found_idx = 99;
  bool arg0_found = false;
  bool opt_found = true;
  size_t out_idx = 99;
  EXPECT_OK(ResolveSignatureTensorIndices(
      model, "encode",
      {
          {"arg0", {"serving_default_args_0:0"}, &arg0_idx, true, &arg0_found},
          {"pos", {"position", "positions"}, &pos_idx},
          {"opt", {"unused_opt"}, &opt_idx, /*required=*/false, &opt_found},
          {"opt_no_found",
           {"unused_opt_2"},
           &opt_no_found_idx,
           /*required=*/false,
           /*found_out=*/nullptr},
      },
      {
          {"enc_out", {"enc_out"}, &out_idx},
      }));
  EXPECT_EQ(arg0_idx, 0u);
  EXPECT_TRUE(arg0_found);
  EXPECT_EQ(pos_idx, 1u);
  EXPECT_FALSE(opt_found);
  EXPECT_EQ(opt_no_found_idx, 99u);
  EXPECT_EQ(out_idx, 0u);

  // Error branches for signature/tensor resolution.
  EXPECT_THAT(GetSignatureTensorNames(model, "missing", /*is_input=*/true),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      GetSignatureTensorNames(model, /*signature_key=*/"", /*is_input=*/true),
      IsOk());
  EXPECT_THAT(ResolveTensorIndex({"a"}, {}, "empty_candidates"),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ResolveSignatureTensorIndices(
                  model, "encode", {{"null_out", {"positions"}, nullptr}}),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       ::testing::HasSubstr("index_out")));
  EXPECT_THAT(
      ResolveSignatureTensorIndices(
          model, "encode",
          {{"null_opt_out", {"unused_opt"}, nullptr, /*required=*/false}}),
      StatusIs(absl::StatusCode::kInvalidArgument,
               ::testing::HasSubstr("index_out")));
  EXPECT_THAT(ResolveSignatureTensorIndices(
                  model, "encode", {{"missing_req", {"nope"}, &arg0_idx}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  // Misconfigured optional bindings with empty candidate_names must fail fast.
  bool empty_opt_found = true;
  EXPECT_THAT(ResolveSignatureTensorIndices(model, "encode",
                                            {{"empty_opt_with_found",
                                              {},
                                              &opt_idx,
                                              /*required=*/false,
                                              &empty_opt_found}}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_TRUE(empty_opt_found);
  EXPECT_THAT(ResolveSignatureTensorIndices(model, "encode",
                                            {{"empty_opt_no_found",
                                              {},
                                              &opt_idx,
                                              /*required=*/false,
                                              /*found_out=*/nullptr}}),
              StatusIs(absl::StatusCode::kInvalidArgument));

  EXPECT_THAT(ResolveSignatureArgInputIndex(model, 0),
              absl_testing::IsOkAndHolds(0u));
  EXPECT_THAT(ResolveSignatureArgInputIndex(model, 0, "", "encode"),
              absl_testing::IsOkAndHolds(0u));
  EXPECT_THAT(ResolveSignatureArgInputIndex(model, 1, "positions", "encode"),
              absl_testing::IsOkAndHolds(1u));
  // Non-positional matches (i != arg_index) for prefixed, exact, suffixed, and
  // fallback tensor names.
  EXPECT_THAT(ResolveSignatureArgInputIndex(model, 0, "", "reordered"),
              absl_testing::IsOkAndHolds(1u));
  EXPECT_THAT(ResolveSignatureArgInputIndex(model, 1, "", "reordered"),
              absl_testing::IsOkAndHolds(2u));
  EXPECT_THAT(ResolveSignatureArgInputIndex(model, 2, "", "reordered"),
              absl_testing::IsOkAndHolds(3u));
  EXPECT_THAT(ResolveSignatureArgInputIndex(model, 3, "positions", "reordered"),
              absl_testing::IsOkAndHolds(0u));
  // Positional fallback when neither args_N nor fallback_name matches.
  EXPECT_THAT(ResolveSignatureArgInputIndex(model, 1, "other_name", "encode"),
              absl_testing::IsOkAndHolds(1u));
  EXPECT_THAT(ResolveSignatureArgInputIndex(model, 5, "", "encode"),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(ResolveSignatureArgInputIndex(model, 0, "", "missing"),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(ModelUtilsTest, BundleRegistrationAndCpuSubmodelHelpers) {
  const std::string tflite_bytes = BuildMultiSignatureTfliteModelBuffer({
      TestSignatureSpec{
          .key = "predict",
          .inputs = {{"x", {1, 2}, tflite::TensorType_FLOAT32}},
          .outputs = {{"y", {1, 2}, tflite::TensorType_FLOAT32, {1.0f, 2.0f}}},
      },
      TestSignatureSpec{
          .key = "unused",
          .inputs = {{"x", {1, 2}, tflite::TensorType_FLOAT32}},
          .outputs = {{"y", {1, 2}, tflite::TensorType_FLOAT32}},
      },
  });
  const std::filesystem::path bundle_dir =
      std::filesystem::path(::testing::TempDir()) / "model_utils_bundle_dir";
  std::filesystem::remove_all(bundle_dir);
  std::filesystem::create_directories(bundle_dir);
  const std::filesystem::path bundle_path =
      bundle_dir / "model_utils_test.litertlm";
  ASSERT_OK(WriteLitertLmTestBundle(
      bundle_path,
      {
          MakeTfLiteModelSection("tf_lite_text_encoder", tflite_bytes),
          MakeTfLiteModelSection("tf_lite_diffusion_transformer_single_block_0",
                                 tflite_bytes),
          MakeTfLiteModelSection("tf_lite_diffusion_transformer_single_block_1",
                                 tflite_bytes),
          MakeGenericBinarySection("custom_shard", tflite_bytes),
      }));

  ASSERT_OK_AND_ASSIGN(auto lm_res,
                       ResolveOrOpenLmResources(bundle_path.string(), nullptr));
  ASSERT_NE(lm_res, nullptr);
  // Passing non-null existing_resources returns it directly.
  EXPECT_THAT(ResolveOrOpenLmResources("", lm_res),
              absl_testing::IsOkAndHolds(lm_res));
  EXPECT_THAT(ResolveOrOpenLmResources("", nullptr),
              StatusIs(absl::StatusCode::kNotFound));
  EXPECT_THAT(ResolveOrOpenLmResources("/non/existent/bundle_dir", nullptr),
              StatusIs(absl::StatusCode::kNotFound));

  auto env_or = Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  auto env = std::make_shared<Environment>(std::move(*env_or));
  ModelResources res(env);
  ASSERT_FALSE(res.HasLmModelResources());
  const ModelOptions opts =
      MakeModelOptions(bundle_path.string(), ":nocache", lm::Backend::CPU, 1);

  // Null lm_resources must be rejected before compiling or attaching.
  const std::shared_ptr<lm::ModelResources> null_lm_res;
  EXPECT_THAT(
      CompileAndRegisterTfLiteSection(
          *env, null_lm_res, opts,
          lm::proto::Text2ImageMetadata::TF_LITE_TEXT_ENCODER, "null_enc", res),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CompileAndRegisterTfLiteSection(*env, null_lm_res, opts,
                                              "tf_lite_text_encoder",
                                              "null_enc_wire", res),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CompileAndRegisterGenericBinarySection(
                  *env, null_lm_res, opts, "custom_shard", "null_shard", res),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CompileIndexedTfLiteSections(
                  *env, null_lm_res, opts,
                  absl::Span<const absl::string_view>{}, "null_block_", res),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_FALSE(res.HasLmModelResources());

  // First registration auto-attaches lm_res so `res` owns the backing buffers.
  EXPECT_OK(CompileAndRegisterTfLiteSection(
      *env, lm_res, opts, lm::proto::Text2ImageMetadata::TF_LITE_TEXT_ENCODER,
      "text_enc", res));
  EXPECT_TRUE(res.HasCompiledModel("text_enc"));
  EXPECT_EQ(res.GetLmModelResources(), lm_res);

  // Wire-string overloads of section compilation helpers.
  EXPECT_OK(CompileAndRegisterTfLiteSection(
      *env, lm_res, opts, "tf_lite_text_encoder", "text_enc_wire", res));
  EXPECT_TRUE(res.HasCompiledModel("text_enc_wire"));

  constexpr absl::string_view kWireBlocks[] = {
      "tf_lite_diffusion_transformer_single_block_0",
      "tf_lite_diffusion_transformer_single_block_1",
  };
  EXPECT_OK(CompileIndexedTfLiteSections(*env, lm_res, opts,
                                         absl::MakeConstSpan(kWireBlocks),
                                         "wire_block_", res));
  EXPECT_TRUE(res.HasCompiledModel("wire_block_0"));
  EXPECT_TRUE(res.HasCompiledModel("wire_block_1"));

  constexpr lm::proto::Text2ImageMetadata::TfLiteModelType kBlocks[] = {
      lm::proto::Text2ImageMetadata::
          TF_LITE_DIFFUSION_TRANSFORMER_SINGLE_BLOCK_0,
      lm::proto::Text2ImageMetadata::
          TF_LITE_DIFFUSION_TRANSFORMER_SINGLE_BLOCK_1,
  };
  EXPECT_OK(CompileIndexedTfLiteSections(
      *env, lm_res, opts, absl::MakeConstSpan(kBlocks), "block_", res));
  EXPECT_TRUE(res.HasCompiledModel("block_0"));
  EXPECT_TRUE(res.HasCompiledModel("block_1"));

  EXPECT_OK(CompileAndRegisterGenericBinarySection(
      *env, lm_res, opts, "custom_shard", "shard", res));
  EXPECT_TRUE(res.HasCompiledModel("shard"));

  // Registering sections from a different lm::ModelResources into the same
  // omni::ModelResources must fail to prevent unowned dangling FlatBuffers.
  ASSERT_OK_AND_ASSIGN(auto other_lm_res,
                       ResolveOrOpenLmResources(bundle_path.string(), nullptr));
  ASSERT_NE(other_lm_res.get(), lm_res.get());
  EXPECT_THAT(CompileAndRegisterTfLiteSection(*env, other_lm_res, opts,
                                              "tf_lite_text_encoder",
                                              "mismatched_enc", res),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      CompileAndRegisterGenericBinarySection(
          *env, other_lm_res, opts, "custom_shard", "mismatched_shard", res),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(CompileIndexedTfLiteSections(*env, other_lm_res, opts,
                                           absl::MakeConstSpan(kWireBlocks),
                                           "mismatched_block_", res),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_EQ(res.GetLmModelResources(), lm_res);
  EXPECT_FALSE(res.HasCompiledModel("mismatched_enc"));
  EXPECT_FALSE(res.HasCompiledModel("mismatched_shard"));
  EXPECT_FALSE(res.HasCompiledModel("mismatched_block_0"));

  // Passing a directory containing a `.litertlm` bundle resolves the bundle
  // file for cache key computation and cleans stale XNNPACK caches.
  const std::filesystem::path stale_cache =
      bundle_dir / "sub_1_2.xnnpack_cache";
  std::ofstream(stale_cache.string()) << "stale";
  OmniEngine::Settings settings;
  settings.model_path = bundle_dir.string();
  settings.cache_dir = bundle_dir.string();
  settings.backend = OmniEngine::Settings::Backend::kGpu;
  settings.num_threads = 1;
  ASSERT_OK_AND_ASSIGN(
      auto cpu_sub,
      CreateCpuSubmodelCompiledModel(
          "sub", settings, *env, lm_res.get(),
          lm::proto::Text2ImageMetadata::TF_LITE_TEXT_ENCODER, {"predict"}));
  EXPECT_TRUE(HasSignature(*cpu_sub, "predict"));
  EXPECT_FALSE(std::filesystem::exists(stale_cache));

  // Empty selected_signatures and disabled dynamic XNNPACK path.
  settings.cache_dir = ":nocache";
  ASSERT_OK_AND_ASSIGN(
      auto cpu_sub_all,
      CreateCpuSubmodelCompiledModel(
          "sub_all", settings, *env, lm_res.get(),
          lm::proto::Text2ImageMetadata::TF_LITE_TEXT_ENCODER,
          /*selected_signatures=*/{}, /*enable_dynamic_xnnpack=*/false));
  EXPECT_TRUE(HasSignature(*cpu_sub_all, "predict"));
  EXPECT_TRUE(HasSignature(*cpu_sub_all, "unused"));
  std::filesystem::remove_all(bundle_dir);
}

TEST(ModelUtilsTest, MakeModelOptionsPopulatesAllFields) {
  const ModelOptions default_opts =
      MakeModelOptions("/models/a", "/cache/a", lm::Backend::CPU, 2);
  EXPECT_EQ(default_opts.model_dir, "/models/a");
  EXPECT_EQ(default_opts.cache_dir, "/cache/a");
  EXPECT_EQ(default_opts.backend, lm::Backend::CPU);
  EXPECT_EQ(default_opts.num_threads, 2);
  EXPECT_FALSE(default_opts.force_fp32_on_gpu);

  const ModelOptions gpu_opts = MakeModelOptions(
      "/models/b", "/cache/b", lm::Backend::GPU, 6, /*force_fp32_on_gpu=*/true);
  EXPECT_EQ(gpu_opts.model_dir, "/models/b");
  EXPECT_EQ(gpu_opts.cache_dir, "/cache/b");
  EXPECT_EQ(gpu_opts.backend, lm::Backend::GPU);
  EXPECT_EQ(gpu_opts.num_threads, 6);
  EXPECT_TRUE(gpu_opts.force_fp32_on_gpu);
}

TEST(ModelUtilsTest, CreateCpuSubmodelOptionsConfiguresDynamicXnnpack) {
  OmniEngine::Settings settings;
  settings.model_path = "/tmp/fake_model.tflite";
  settings.cache_dir = std::string(kNoCacheDir);
  settings.backend = OmniEngine::Settings::Backend::kGpu;
  settings.num_threads = 3;

  ASSERT_OK_AND_ASSIGN(
      Options enabled_opts,
      internal::CreateCpuSubmodelOptions(
          "sub_dyn", settings, /*has_lm_resources=*/false,
          /*selected_signatures=*/{}, /*enable_dynamic_xnnpack=*/true));
  auto enabled_accel = enabled_opts.GetHardwareAccelerators();
  ASSERT_TRUE(enabled_accel.HasValue());
  EXPECT_EQ(*enabled_accel, static_cast<int>(HwAccelerators::kCpu));
  auto enabled_cpu = enabled_opts.GetOptions<CpuOptions>();
  ASSERT_TRUE(enabled_cpu.HasValue());
  auto enabled_threads = enabled_cpu->GetNumThreads();
  ASSERT_TRUE(enabled_threads.HasValue());
  EXPECT_EQ(*enabled_threads, 3);
  auto enabled_flags = enabled_cpu->GetXNNPackFlags();
  ASSERT_TRUE(enabled_flags.HasValue());
  EXPECT_NE(
      *enabled_flags & TFLITE_XNNPACK_DELEGATE_FLAG_DYNAMIC_FULLY_CONNECTED,
      0u);
  EXPECT_NE(
      *enabled_flags & TFLITE_XNNPACK_DELEGATE_FLAG_ENABLE_LATEST_OPERATORS,
      0u);

  ASSERT_OK_AND_ASSIGN(
      Options disabled_opts,
      internal::CreateCpuSubmodelOptions(
          "sub_static", settings, /*has_lm_resources=*/false,
          /*selected_signatures=*/{}, /*enable_dynamic_xnnpack=*/false));
  auto disabled_cpu = disabled_opts.GetOptions<CpuOptions>();
  ASSERT_TRUE(disabled_cpu.HasValue());
  auto disabled_flags = disabled_cpu->GetXNNPackFlags();
  ASSERT_TRUE(disabled_flags.HasValue());
  EXPECT_EQ(*disabled_flags, 0u);
}

}  // namespace
}  // namespace litert::omni
