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

#include "runtime/executor/llm_executor_settings.h"

#include <filesystem>  // NOLINT: Required for path manipulation.
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/mtp_gating_policy.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/proto/executor_metadata.pb.h"
#include "runtime/util/scoped_file.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

#if defined(_WIN32)
constexpr absl::string_view kPathToModel1 = "\\path\\to\\model1";
constexpr absl::string_view kPathToModel1Tflite = "\\path\\to\\model1.tflite";
constexpr absl::string_view kPathToModel1TfliteCache =
    "\\path\\to\\model1.tflite.cache";
constexpr absl::string_view kPathToCache = "\\path\\to\\cache";
constexpr absl::string_view kWeightCachePath = "\\weight\\cache\\path";
constexpr absl::string_view kWeightCachePathWithSeparator =
    "\\weight\\cache\\path\\";
constexpr absl::string_view kWeightCachePathFile =
    "\\weight\\cache\\path\\model1.tflite.cache";
constexpr absl::string_view kWeightCachePathXnnpackFile =
    "\\weight\\cache\\path\\model1.tflite.xnnpack_cache";
constexpr absl::string_view kModel1TfliteCustomSuffix =
    "\\path\\to\\model1.tflite.custom_suffix";
#else
constexpr absl::string_view kPathToModel1 = "/path/to/model1";
constexpr absl::string_view kPathToModel1Tflite = "/path/to/model1.tflite";
constexpr absl::string_view kPathToModel1TfliteCache =
    "/path/to/model1.tflite.cache";
constexpr absl::string_view kPathToCache = "/path/to/cache";
constexpr absl::string_view kWeightCachePath = "/weight/cache/path";
constexpr absl::string_view kWeightCachePathWithSeparator =
    "/weight/cache/path/";
constexpr absl::string_view kWeightCachePathFile =
    "/weight/cache/path/model1.tflite.cache";
constexpr absl::string_view kWeightCachePathXnnpackFile =
    "/weight/cache/path/model1.tflite.xnnpack_cache";
constexpr absl::string_view kModel1TfliteCustomSuffix =
    "/path/to/model1.tflite.custom_suffix";
#endif

#ifdef __APPLE__
constexpr absl::string_view kExpectedPreferTextureWeightsString =
    "prefer_texture_weights: 0";
#else
constexpr absl::string_view kExpectedPreferTextureWeightsString =
    "prefer_texture_weights: 1";
#endif  // __APPLE__

using absl::StatusCode::kInvalidArgument;
using ::testing::VariantWith;
using ::testing::status::StatusIs;

TEST(LlmExecutorConfigTest, Backend) {
  Backend backend;
  std::stringstream oss;
  backend = Backend::GPU_ARTISAN;
  oss << backend;
  EXPECT_EQ(oss.str(), "GPU_ARTISAN");

  backend = Backend::GPU;
  oss.str("");
  oss << backend;
  EXPECT_EQ(oss.str(), "GPU");

  backend = Backend::CPU;
  oss.str("");
  oss << backend;
  EXPECT_EQ(oss.str(), "CPU");

  backend = Backend::GOOGLE_TENSOR_ARTISAN;
  oss.str("");
  oss << backend;
  EXPECT_EQ(oss.str(), "GOOGLE_TENSOR_ARTISAN");

  backend = Backend::NPU;
  oss.str("");
  oss << backend;
  EXPECT_EQ(oss.str(), "NPU");
}

TEST(LlmExecutorConfigTest, StringToBackend) {
  ASSERT_OK_AND_ASSIGN(auto backend, GetBackendFromString("gpu_artisan"));
  EXPECT_EQ(backend, Backend::GPU_ARTISAN);
  ASSERT_OK_AND_ASSIGN(backend, GetBackendFromString("gpu"));
  EXPECT_EQ(backend, Backend::GPU);
  ASSERT_OK_AND_ASSIGN(backend, GetBackendFromString("cpu"));
  EXPECT_EQ(backend, Backend::CPU);
  ASSERT_OK_AND_ASSIGN(backend, GetBackendFromString("google_tensor_artisan"));
  EXPECT_EQ(backend, Backend::GOOGLE_TENSOR_ARTISAN);
  ASSERT_OK_AND_ASSIGN(backend, GetBackendFromString("npu"));
  EXPECT_EQ(backend, Backend::NPU);
}

TEST(LlmExecutorConfigTest, ActivationDataType) {
  ActivationDataType act;
  std::stringstream oss;
  act = ActivationDataType::FLOAT32;
  oss << act;
  EXPECT_EQ(oss.str(), "FLOAT32");

  act = ActivationDataType::FLOAT16;
  oss.str("");
  oss << act;
  EXPECT_EQ(oss.str(), "FLOAT16");
}

TEST(LlmExecutorConfigTest, FakeWeightsMode) {
  FakeWeightsMode fake_weights_mode;
  std::stringstream oss;
  fake_weights_mode = FakeWeightsMode::FAKE_WEIGHTS_NONE;
  oss << fake_weights_mode;
  EXPECT_EQ(oss.str(), "FAKE_WEIGHTS_NONE");

  fake_weights_mode = FakeWeightsMode::FAKE_WEIGHTS_8BITS_ALL_LAYERS;
  oss.str("");
  oss << fake_weights_mode;
  EXPECT_EQ(oss.str(), "FAKE_WEIGHTS_8BITS_ALL_LAYERS");

  fake_weights_mode = FakeWeightsMode::FAKE_WEIGHTS_ATTN_8_FFN_4_EMB_4;
  oss.str("");
  oss << fake_weights_mode;
  EXPECT_EQ(oss.str(), "FAKE_WEIGHTS_ATTN_8_FFN_4_EMB_4");
}

TEST(LlmExecutorConfigTest, FileFormat) {
  std::stringstream oss;

  oss.str("");
  oss << FileFormat::TFLITE;
  EXPECT_EQ(oss.str(), "TFLITE");

  oss.str("");
  oss << FileFormat::TASK;
  EXPECT_EQ(oss.str(), "TASK");

  oss.str("");
  oss << FileFormat::LITERT_LM;
  EXPECT_EQ(oss.str(), "LITERT_LM");
}

TEST(LlmExecutorConfigTest, ModelAssets) {
  auto model_assets = ModelAssets::Create(kPathToModel1);
  ASSERT_OK(model_assets);
  std::stringstream oss;
  oss << *model_assets;
  const std::string expected_output =
      absl::StrCat("model_path: ", kPathToModel1,
                   "\nfake_weights_mode: FAKE_WEIGHTS_NONE\n");
  EXPECT_EQ(oss.str(), expected_output);
}

TEST(LlmExecutorConfigTest, KvCacheType) {
  std::stringstream oss;
  oss << KvCacheType::DEFAULT;
  EXPECT_EQ(oss.str(), "DEFAULT");

  oss.str("");
  oss << KvCacheType::INT8;
  EXPECT_EQ(oss.str(), "INT8");
}

GpuArtisanConfig CreateGpuArtisanConfig() {
  GpuArtisanConfig config;
  config.num_output_candidates = 1;
  config.wait_for_weight_uploads = true;
  config.num_decode_steps_per_sync = 3;
  config.sequence_batch_size = 16;
  config.supported_lora_ranks = {4, 16};
  config.max_top_k = 40;
  config.enable_decode_logits = true;
  config.use_submodel = true;
  config.head_chunked_attention_mib = 512;
  config.kv_cache_type = KvCacheType::INT8;
  config.num_draft_tokens = 2;
  return config;
}

TEST(LlmExecutorConfigTest, GpuArtisanConfig) {
  GpuArtisanConfig default_config;
  EXPECT_EQ(default_config.head_chunked_attention_mib, 0);
  EXPECT_EQ(default_config.kv_cache_type, KvCacheType::DEFAULT);
  EXPECT_EQ(default_config.num_draft_tokens, 0);

  GpuArtisanConfig config = CreateGpuArtisanConfig();
  std::stringstream oss;
  oss << config;
  const std::string expected_output =
      absl::StrCat(R"(num_output_candidates: 1
wait_for_weight_uploads: 1
num_decode_steps_per_sync: 3
sequence_batch_size: 16
supported_lora_ranks: vector of 2 elements: [4, 16]
max_top_k: 40
enable_decode_logits: 1
enable_external_embeddings: 0
use_submodel: 1
)",
                   kExpectedPreferTextureWeightsString, R"(
set_enable_host_mapped_pointer: 1
disallow_8bit_convs: 1
head_chunked_attention_mib: 512
kv_cache_type: INT8
num_draft_tokens: 2
)");
  EXPECT_EQ(oss.str(), expected_output);
}

TEST(LlmExecutorConfigTest, LlmExecutorSettings) {
  auto model_assets = ModelAssets::Create(kPathToModel1);
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings,
                       LlmExecutorSettings::CreateDefault(
                           *std::move(model_assets), Backend::GPU_ARTISAN));
  settings.SetBackendConfig(CreateGpuArtisanConfig());
  settings.SetMaxNumTokens(1024);
  settings.SetActivationDataType(ActivationDataType::FLOAT16);
  settings.SetMaxNumImages(1);
  settings.SetCacheDir(std::string(kPathToCache));

  std::stringstream oss;
  oss << settings;
  std::string expected_output = absl::StrCat(
      R"(backend: GPU_ARTISAN
backend_config:
num_output_candidates: 1
wait_for_weight_uploads: 1
num_decode_steps_per_sync: 3
sequence_batch_size: 16
supported_lora_ranks: vector of 2 elements: [4, 16]
max_top_k: 40
enable_decode_logits: 1
enable_external_embeddings: 0
use_submodel: 1
)",
      kExpectedPreferTextureWeightsString, R"(
set_enable_host_mapped_pointer: 1
disallow_8bit_convs: 1
head_chunked_attention_mib: 512
kv_cache_type: INT8
num_draft_tokens: 2

max_tokens: 1024
activation_data_type: FLOAT16
max_num_images: 1
lora_rank: 0
pad_token_id: -1
cache_dir: )",
      kPathToCache, R"(
cache_file: Not set
litert_dispatch_lib_dir: Not set
litert_compiler_lib_dir: Not set
model_assets: model_path: )",
      kPathToModel1, R"(
fake_weights_mode: FAKE_WEIGHTS_NONE

advanced_settings: Not set
speculative_decoding_config: SpeculativeDecodingConfig{mode: Not set, lenience: Not set}
)");  // Original output
  EXPECT_EQ(oss.str(), expected_output);
}

TEST(LlmExecutorConfigTest, LlmExecutorSettingsWithAdvancedSettings) {
  auto model_assets = ModelAssets::Create(kPathToModel1);
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings,
                       LlmExecutorSettings::CreateDefault(
                           *std::move(model_assets), Backend::GPU_ARTISAN));
  settings.SetBackendConfig(CreateGpuArtisanConfig());
  settings.SetMaxNumTokens(1024);
  settings.SetActivationDataType(ActivationDataType::FLOAT16);
  settings.SetMaxNumImages(1);
  settings.SetCacheDir(std::string(kPathToCache));
  settings.SetAdvancedSettings(AdvancedSettings{
      .prefill_batch_sizes = {128, 256},
      .num_output_candidates = 3,
      .configure_magic_numbers = true,
      .verify_magic_numbers = true,
      .clear_kv_cache_before_prefill = false,
      .num_logits_to_print_after_decode = 10,
      .gpu_madvise_original_shared_tensors = true,
      .gpu_enable_metal_residency_set = false,
      .is_benchmark = true,
      .enable_profiling = true,
      .preferred_device_substr = "nvidia",
      .num_threads_to_upload = 4,
      .num_threads_to_compile = 2,
      .num_steps_of_command_buffer_preparations = 0,
      .convert_weights_on_gpu = true,
      .wait_for_weights_conversion_complete_in_benchmark = false,
      .optimize_shader_compilation = false,
      .cache_compiled_shaders_only = true,
      .share_constant_tensors = false,
      .sampler_handles_input = false,
      .allow_src_quantized_fc_conv_ops = true,
      .hint_waiting_for_completion = false,
      .enable_speculative_decoding = false,
      .disable_delegate_clustering = false,
      .hint_kernel_batch_size = 10,
  });

  std::stringstream oss;
  oss << settings;
  std::string expected_output = absl::StrCat(
      R"(backend: GPU_ARTISAN
backend_config:
num_output_candidates: 1
wait_for_weight_uploads: 1
num_decode_steps_per_sync: 3
sequence_batch_size: 16
supported_lora_ranks: vector of 2 elements: [4, 16]
max_top_k: 40
enable_decode_logits: 1
enable_external_embeddings: 0
use_submodel: 1
)",
      kExpectedPreferTextureWeightsString, R"(
set_enable_host_mapped_pointer: 1
disallow_8bit_convs: 1
head_chunked_attention_mib: 512
kv_cache_type: INT8
num_draft_tokens: 2

max_tokens: 1024
activation_data_type: FLOAT16
max_num_images: 1
lora_rank: 0
pad_token_id: -1
cache_dir: )",
      kPathToCache, R"(
cache_file: Not set
litert_dispatch_lib_dir: Not set
litert_compiler_lib_dir: Not set
model_assets: model_path: )",
      kPathToModel1, R"(
fake_weights_mode: FAKE_WEIGHTS_NONE

advanced_settings: prefill_batch_sizes: [128, 256]
num_output_candidates: 3
configure_magic_numbers: 1
allow_context_length_expansion: 0
verify_magic_numbers: 1
clear_kv_cache_before_prefill: 0
num_logits_to_print_after_decode: 10
gpu_madvise_original_shared_tensors: 1
gpu_enable_metal_residency_set: 0
is_benchmark: 1
enable_profiling: 1
preferred_device_substr: nvidia
num_threads_to_upload: 4
num_threads_to_compile: 2
num_steps_of_command_buffer_preparations: 0
convert_weights_on_gpu: 1
wait_for_weights_conversion_complete_in_benchmark: 0
optimize_shader_compilation: 0
cache_compiled_shaders_only: 1
share_constant_tensors: 0
sampler_handles_input: 0
allow_src_quantized_fc_conv_ops: 1
hint_waiting_for_completion: 0
gpu_context_low_priority: Not set
enable_speculative_decoding: 0
disable_delegate_clustering: 0
hint_kernel_batch_size: 10
error_on_invalid_sampled_token_id: 0
mtp_gating_config: Not set

speculative_decoding_config: SpeculativeDecodingConfig{mode: Not set, lenience: Not set}
)");  // Original output string.
  EXPECT_EQ(oss.str(), expected_output);
}

TEST(LlmExecutorConfigTest, EffectiveSpeculativeDecodingMode) {
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create(kPathToModel1));
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          std::move(model_assets)));
  // Unset: off.
  EXPECT_EQ(settings.GetEffectiveSpeculativeDecodingMode(),
            SpeculativeDecodingMode::kOff);

  // The deprecated boolean means kOn when the config sets no mode.
  AdvancedSettings advanced_settings;
  advanced_settings.enable_speculative_decoding = true;
  settings.SetAdvancedSettings(advanced_settings);
  EXPECT_EQ(settings.GetEffectiveSpeculativeDecodingMode(),
            SpeculativeDecodingMode::kOn);

  // The config's mode wins over the deprecated boolean.
  settings.SetSpeculativeDecodingConfig(
      {.mode = SpeculativeDecodingMode::kOff});
  EXPECT_EQ(settings.GetEffectiveSpeculativeDecodingMode(),
            SpeculativeDecodingMode::kOff);
  settings.SetSpeculativeDecodingConfig(
      {.mode = SpeculativeDecodingMode::kAdaptive});
  EXPECT_EQ(settings.GetEffectiveSpeculativeDecodingMode(),
            SpeculativeDecodingMode::kAdaptive);

  std::stringstream oss;
  oss << settings;
  EXPECT_THAT(
      oss.str(),
      ::testing::HasSubstr(
          "speculative_decoding_config: "
          "SpeculativeDecodingConfig{mode: ADAPTIVE, lenience: Not set}"));
}

TEST(LlmExecutorConfigTest, AdvancedSettingsWithErrorOnInvalidSampledTokenId) {
  auto model_assets = ModelAssets::Create(kPathToModel1);
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings,
                       LlmExecutorSettings::CreateDefault(
                           *std::move(model_assets), Backend::GPU_ARTISAN));
  settings.SetAdvancedSettings(AdvancedSettings{
      .error_on_invalid_sampled_token_id = true,
  });

  std::stringstream oss;
  oss << settings;
  EXPECT_THAT(oss.str(),
              ::testing::HasSubstr("error_on_invalid_sampled_token_id: 1"));

  settings.SetAdvancedSettings(AdvancedSettings{
      .error_on_invalid_sampled_token_id = false,
  });
  oss.str("");
  oss << settings;
  EXPECT_THAT(oss.str(),
              ::testing::HasSubstr("error_on_invalid_sampled_token_id: 0"));

  AdvancedSettings adv1{.error_on_invalid_sampled_token_id = true};
  AdvancedSettings adv2{.error_on_invalid_sampled_token_id = false};
  EXPECT_NE(adv1, adv2);
  adv2.error_on_invalid_sampled_token_id = true;
  EXPECT_EQ(adv1, adv2);
}

TEST(LlmExecutorConfigTest, AdvancedSettingsWithMtpGatingConfig) {
  AdvancedSettings defaults;
  EXPECT_EQ(defaults.mtp_gating_config, std::nullopt);

  AdvancedSettings adv{.mtp_gating_config = MtpGatingConfig{
                           .ema_half_life_steps = 8,
                           .deadband = 0.1,
                           .profit_margin = 0.2,
                           .probe_interval = 32,
                           .forced_switch_period = 16,
                       }};
  EXPECT_NE(adv, defaults);
  AdvancedSettings same = adv;
  EXPECT_EQ(adv, same);
  same.mtp_gating_config->max_probe_interval = 256;
  EXPECT_NE(adv, same);

  std::stringstream oss;
  oss << adv;
  EXPECT_THAT(oss.str(),
              ::testing::HasSubstr(
                  "mtp_gating_config: MtpGatingConfig{ema_half_life_steps=8, "
                  "min_samples=16, deadband=0.1, profit_margin=0.2, "
                  "probe_interval=32, probe_length=4, max_probe_interval=128, "
                  "max_flap_probe_interval=512, forced_switch_period=16}\n"));
}

TEST(LlmExecutorConfigTest, AdvancedSettingsWithGpuContextLowPriority) {
  auto model_assets = ModelAssets::Create(kPathToModel1);
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings,
                       LlmExecutorSettings::CreateDefault(
                           *std::move(model_assets), Backend::GPU_ARTISAN));
  settings.SetAdvancedSettings(AdvancedSettings{
      .gpu_context_low_priority = true,
  });

  std::stringstream oss;
  oss << settings;
  EXPECT_THAT(oss.str(), ::testing::HasSubstr("gpu_context_low_priority: 1"));

  settings.SetAdvancedSettings(AdvancedSettings{
      .gpu_context_low_priority = false,
  });
  oss.str("");
  oss << settings;
  EXPECT_THAT(oss.str(), ::testing::HasSubstr("gpu_context_low_priority: 0"));
}

TEST(LlmExecutorConfigTest, AdvancedSettingsWithHintKernelBatchSize) {
  auto model_assets = ModelAssets::Create(kPathToModel1);
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings,
                       LlmExecutorSettings::CreateDefault(
                           *std::move(model_assets), Backend::GPU_ARTISAN));
  settings.SetAdvancedSettings(AdvancedSettings{
      .hint_kernel_batch_size = 10,
  });

  std::stringstream oss;
  oss << settings;
  EXPECT_THAT(oss.str(), ::testing::HasSubstr("hint_kernel_batch_size: 10"));

  settings.SetAdvancedSettings(AdvancedSettings{
      .hint_kernel_batch_size = -1,
  });
  oss.str("");
  oss << settings;
  EXPECT_THAT(oss.str(), ::testing::HasSubstr("hint_kernel_batch_size: -1"));
}

TEST(LlmExecutorConfigTest, AdvancedSettingsWithEnableProfiling) {
  auto model_assets = ModelAssets::Create(kPathToModel1);
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings,
                       LlmExecutorSettings::CreateDefault(
                           *std::move(model_assets), Backend::GPU_ARTISAN));
  settings.SetAdvancedSettings(AdvancedSettings{
      .enable_profiling = true,
  });

  std::stringstream oss;
  oss << settings;
  EXPECT_THAT(oss.str(), ::testing::HasSubstr("enable_profiling: 1"));

  settings.SetAdvancedSettings(AdvancedSettings{
      .enable_profiling = false,
  });
  oss.str("");
  oss << settings;
  EXPECT_THAT(oss.str(), ::testing::HasSubstr("enable_profiling: 0"));
}

TEST(LlmExecutorConfigTest, LitertLibDirs) {
  auto model_assets = ModelAssets::Create(kPathToModel1);
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings,
                       LlmExecutorSettings::CreateDefault(
                           *std::move(model_assets), Backend::NPU));
  EXPECT_TRUE(settings.GetLitertCompilerLibDir().empty());

  settings.SetLitertDispatchLibDir("/path/to/dispatch");
  settings.SetLitertCompilerLibDir("/path/to/compiler");
  EXPECT_EQ(settings.GetLitertCompilerLibDir(), "/path/to/compiler");

  std::stringstream oss;
  oss << settings;
  EXPECT_THAT(
      oss.str(),
      ::testing::AllOf(
          ::testing::HasSubstr("litert_dispatch_lib_dir: /path/to/dispatch\n"),
          ::testing::HasSubstr(
              "litert_compiler_lib_dir: /path/to/compiler\n")));
}

TEST(GetWeightCacheFileTest, CacheDirAndModelPath) {
  auto model_assets = ModelAssets::Create(kPathToModel1Tflite);
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          *std::move(model_assets)));
  settings.SetCacheDir(std::string(kWeightCachePath));

  ASSERT_OK_AND_ASSIGN(auto weight_cache_file, settings.GetWeightCacheFile());
  EXPECT_THAT(weight_cache_file,
              VariantWith<std::string>(std::string(kWeightCachePathFile)));
}

TEST(GetWeightCacheFileTest, CacheDirHasTrailingSeparator) {
  auto model_assets = ModelAssets::Create(kPathToModel1Tflite);
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          *std::move(model_assets)));
  settings.SetCacheDir(std::string(kWeightCachePathWithSeparator));

  ASSERT_OK_AND_ASSIGN(auto weight_cache_file, settings.GetWeightCacheFile());
  EXPECT_THAT(weight_cache_file,
              VariantWith<std::string>(std::string(kWeightCachePathFile)));
}

TEST(GetWeightCacheFileTest, CacheDirAndModelPathAndCustomSuffix) {
  auto model_assets = ModelAssets::Create(kPathToModel1Tflite);
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          *std::move(model_assets)));
  settings.SetCacheDir(std::string(kWeightCachePath));

  ASSERT_OK_AND_ASSIGN(auto weight_cache_file,
                       settings.GetWeightCacheFile(".xnnpack_cache"));
  EXPECT_THAT(weight_cache_file, VariantWith<std::string>(
                                     std::string(kWeightCachePathXnnpackFile)));
}

TEST(LlmExecutorConfigTest, ModelPathOnly) {
  auto model_assets = ModelAssets::Create(kPathToModel1Tflite);
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          *std::move(model_assets)));

  ASSERT_OK_AND_ASSIGN(auto weight_cache_file, settings.GetWeightCacheFile());
  EXPECT_THAT(weight_cache_file,
              VariantWith<std::string>(std::string(kPathToModel1TfliteCache)));
}

TEST(GetWeightCacheFileTest, ModelPathAndSuffix) {
  auto model_assets = ModelAssets::Create(kPathToModel1Tflite);
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          *std::move(model_assets)));

  ASSERT_OK_AND_ASSIGN(auto weight_cache_file,
                       settings.GetWeightCacheFile(".custom_suffix"));
  EXPECT_THAT(weight_cache_file,
              VariantWith<std::string>(std::string(kModel1TfliteCustomSuffix)));
}

TEST(GetWeightCacheFileTest, PreferScopedCacheFileToCacheDir) {
  const auto cache_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.cache";

  ASSERT_OK_AND_ASSIGN(auto cache_file, ScopedFile::Open(cache_path.string()));
  auto shared_cache_file = std::make_shared<ScopedFile>(std::move(cache_file));

  auto model_assets = ModelAssets::Create(kPathToModel1Tflite);
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          *std::move(model_assets)));
  settings.SetScopedCacheFile(shared_cache_file);
  settings.SetCacheDir(std::string(kWeightCachePath));

  ASSERT_OK_AND_ASSIGN(auto weight_cache_file, settings.GetWeightCacheFile());
  EXPECT_THAT(weight_cache_file,
              VariantWith<std::shared_ptr<ScopedFile>>(shared_cache_file));
}

TEST(GetWeightCacheFileTest, PreferScopedCacheFileToScopedModelFile) {
  const auto model_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.litertlm";
  const auto cache_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.cache";

  ASSERT_OK_AND_ASSIGN(auto model_file, ScopedFile::Open(model_path.string()));
  ASSERT_OK_AND_ASSIGN(auto cache_file, ScopedFile::Open(cache_path.string()));
  auto shared_cache_file = std::make_shared<ScopedFile>(std::move(cache_file));

  auto model_assets =
      ModelAssets::Create(std::make_shared<ScopedFile>(std::move(model_file)));
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          *std::move(model_assets)));
  settings.SetScopedCacheFile(shared_cache_file);

  ASSERT_OK_AND_ASSIGN(auto weight_cache_file, settings.GetWeightCacheFile());
  EXPECT_THAT(weight_cache_file,
              VariantWith<std::shared_ptr<ScopedFile>>(shared_cache_file));
}

TEST(GetWeightCacheFileTest, EmptyModelPath) {
  auto model_assets = ModelAssets::Create("");
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          *std::move(model_assets)));
  settings.SetCacheDir(std::string(kWeightCachePath));

  EXPECT_THAT(settings.GetWeightCacheFile(".xnnpack_cache"),
              StatusIs(kInvalidArgument));
}

TEST(GetWeightCacheFileTest, CacheDisabled) {
  const auto cache_path =
      std::filesystem::path(::testing::SrcDir()) /
      "litert_lm/runtime/testdata/test_lm.cache";

  ASSERT_OK_AND_ASSIGN(auto cache_file, ScopedFile::Open(cache_path.string()));

  auto model_assets = ModelAssets::Create(kPathToModel1Tflite);
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          *std::move(model_assets)));
  settings.SetCacheDir(":nocache");
  // This should be ignored in favor of the explicitly disabled cache dir.
  settings.SetScopedCacheFile(
      std::make_shared<ScopedFile>(std::move(cache_file)));

  EXPECT_THAT(settings.GetWeightCacheFile(), StatusIs(kInvalidArgument));
}

TEST(LlmExecutorConfigTest, GetBackendConfig) {
  auto model_assets = ModelAssets::Create(kPathToModel1);
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings,
                       LlmExecutorSettings::CreateDefault(
                           *std::move(model_assets), Backend::GPU_ARTISAN));

  settings.SetBackendConfig(CreateGpuArtisanConfig());

  ASSERT_OK_AND_ASSIGN(auto gpu_config,
                       settings.GetBackendConfig<GpuArtisanConfig>());
  EXPECT_EQ(gpu_config.num_output_candidates, 1);
  EXPECT_TRUE(gpu_config.use_submodel);

  // Test setting via MutableBackendConfig
  ASSERT_OK_AND_ASSIGN(auto mutable_gpu_config,
                       settings.MutableBackendConfig<GpuArtisanConfig>());
  mutable_gpu_config.use_submodel = false;
  settings.SetBackendConfig(mutable_gpu_config);
  ASSERT_OK_AND_ASSIGN(auto updated_gpu_config,
                       settings.GetBackendConfig<GpuArtisanConfig>());
  EXPECT_FALSE(updated_gpu_config.use_submodel);

  EXPECT_THAT(settings.GetBackendConfig<CpuConfig>(),
              StatusIs(kInvalidArgument));
}

TEST(LlmExecutorConfigTest, MutableBackendConfig) {
  auto model_assets = ModelAssets::Create(kPathToModel1);
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings,
                       LlmExecutorSettings::CreateDefault(
                           *std::move(model_assets), Backend::GPU_ARTISAN));
  settings.SetBackendConfig(CreateGpuArtisanConfig());

  ASSERT_OK_AND_ASSIGN(auto gpu_config,
                       settings.MutableBackendConfig<GpuArtisanConfig>());
  gpu_config.num_output_candidates = 2;
  settings.SetBackendConfig(gpu_config);

  ASSERT_OK_AND_ASSIGN(auto gpu_config_after_change,
                       settings.GetBackendConfig<GpuArtisanConfig>());
  EXPECT_EQ(gpu_config_after_change.num_output_candidates, 2);
  EXPECT_THAT(settings.MutableBackendConfig<CpuConfig>(),
              StatusIs(kInvalidArgument));
}

TEST(LlmExecutorConfigTest, SetSupportedLoraRanks) {
  auto model_assets = ModelAssets::Create(kPathToModel1);
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          *std::move(model_assets),
                                          Backend::GPU_ARTISAN, Backend::GPU));
  EXPECT_EQ(settings.GetSamplerBackend(), Backend::GPU);
}

TEST(LlmExecutorConfigTest, NpuConfigDefaults) {
  NpuConfig config;
  // The generic LiteRT compiler-plugin path is opt-in and must default to off
  // so the specialized TF_LITE_AUX NPU executor stays the default behavior.
  EXPECT_FALSE(config.use_generic_litert_compiler_plugin);
  EXPECT_FALSE(config.enable_neon_for_npu_greedy_sampling.has_value());
  EXPECT_FALSE(config.use_hw_masking_for_npu.has_value());
  EXPECT_FALSE(config.use_hw_cache_update_for_npu.has_value());
  EXPECT_FALSE(config.use_hw_ple_for_npu.has_value());
  EXPECT_FALSE(config.enable_npu_non_greedy_sampling.has_value());
  EXPECT_FALSE(config.enable_npu_debug_logging);

  std::stringstream oss;
  oss << config;
  EXPECT_THAT(oss.str(),
              testing::HasSubstr("enable_npu_non_greedy_sampling: nullopt\n"));
  config.enable_npu_non_greedy_sampling = true;
  oss.str("");
  oss << config;
  EXPECT_THAT(oss.str(),
              testing::HasSubstr("enable_npu_non_greedy_sampling: true\n"));
}

TEST(LlmExecutorConfigTest, SelectedSignatures) {
  auto model_assets = ModelAssets::Create("/path/to/model1");
  ASSERT_OK(model_assets);
  ASSERT_OK_AND_ASSIGN(auto settings,
                       LlmExecutorSettings::CreateDefault(
                           *std::move(model_assets), Backend::CPU));
  EXPECT_TRUE(settings.GetSelectedSignatures().empty());

  settings.SetSelectedSignatures({"llm_signature_1", "llm_signature_2"});
  EXPECT_THAT(settings.GetSelectedSignatures(),
              testing::ElementsAre("llm_signature_1", "llm_signature_2"));
}

TEST(LlmExecutorConfigTest, GetAndSetNpuOptions) {
  ASSERT_OK_AND_ASSIGN(auto model_assets, ModelAssets::Create("/path/to/model1"));
  ASSERT_OK_AND_ASSIGN(
      auto settings,
      LlmExecutorSettings::CreateDefault(std::move(model_assets), Backend::NPU));

  EXPECT_EQ(settings.GetNpuOptions().performance_mode,
            NpuPerformanceMode::kBurst);
  EXPECT_FALSE(
      settings.GetNpuOptions().qualcomm_options.htp_context_init_acceleration);

  settings.SetNpuOptions(
      {.performance_mode = NpuPerformanceMode::kBalanced,
       .qualcomm_options = {.htp_context_init_acceleration = true}});
  EXPECT_EQ(settings.GetNpuOptions().performance_mode,
            NpuPerformanceMode::kBalanced);
  EXPECT_TRUE(
      settings.GetNpuOptions().qualcomm_options.htp_context_init_acceleration);

  settings.GetMutableNpuOptions().performance_mode =
      NpuPerformanceMode::kPowerSaver;
  EXPECT_EQ(settings.GetNpuOptions().performance_mode,
            NpuPerformanceMode::kPowerSaver);
}

TEST(LlmExecutorConfigTest, CustomBackendConfigDefaultsAndOptions) {
  const Backend custom_backend = RegisterCustomBackend("custom_test_backend");
  RegisterCustomBackend("other_custom_backend");
  auto assets = ModelAssets::Create("/path/to/model1");
  ASSERT_OK(assets);
  ASSERT_OK_AND_ASSIGN(auto settings, LlmExecutorSettings::CreateDefault(
                                          *std::move(assets), custom_backend));

  // Custom backends default to an empty CustomBackendConfig rather than
  // CpuConfig so user-provided options are not shadowed by built-in defaults.
  EXPECT_FALSE(settings.GetBackendConfig<CpuConfig>().ok());
  ASSERT_OK_AND_ASSIGN(auto custom_config,
                       settings.GetBackendConfig<CustomBackendConfig>());
  EXPECT_TRUE(custom_config.options.empty());
  EXPECT_EQ(settings.GetCustomBackendOption("num_threads"), std::nullopt);

  ASSERT_OK(
      settings.SetCustomBackendOption("custom_test_backend.num_threads", "64"));
  EXPECT_EQ(settings.GetCustomBackendOption("num_threads"), "64");
  EXPECT_EQ(settings.GetCustomBackendOption("custom_test_backend.num_threads"),
            "64");

  ASSERT_OK(settings.SetCustomBackendOptionsFromStrings(
      {" custom_test_backend . max_clusters = 2 ",
       "CUSTOM_TEST_BACKEND.mode=fast=1"}));

  EXPECT_EQ(settings.GetCustomBackendOption("num_threads"), "64");
  EXPECT_EQ(settings.GetCustomBackendOption("max_clusters"), "2");
  EXPECT_EQ(settings.GetCustomBackendOption("mode"), "fast=1");

  // Verify the stored keys in CustomBackendConfig are stripped of the
  // `<backend>.` prefix after validation.
  ASSERT_OK_AND_ASSIGN(auto stored_config,
                       settings.GetBackendConfig<CustomBackendConfig>());
  EXPECT_THAT(stored_config.options, testing::UnorderedElementsAre(
                                         testing::Pair("max_clusters", "2"),
                                         testing::Pair("mode", "fast=1"),
                                         testing::Pair("num_threads", "64")));
  std::stringstream oss;
  oss << stored_config;
  EXPECT_THAT(oss.str(),
              testing::AllOf(testing::HasSubstr("max_clusters: 2\n"),
                             testing::HasSubstr("mode: fast=1\n"),
                             testing::HasSubstr("num_threads: 64\n")));

  // Rejects unqualified keys, mismatched backend prefixes, and malformed pairs.
  EXPECT_FALSE(settings.SetCustomBackendOption("num_threads", "32").ok());
  EXPECT_FALSE(
      settings.SetCustomBackendOption("custom_test_backend. ", "32").ok());
  EXPECT_FALSE(
      settings.SetCustomBackendOption("other_custom_backend.num_threads", "32")
          .ok());
  EXPECT_FALSE(
      settings.SetCustomBackendOptionsFromStrings({"missing_equals"}).ok());
  EXPECT_FALSE(
      settings.SetCustomBackendOptionsFromStrings({"=empty_key"}).ok());
}

TEST(LlmExecutorConfigTest, ResolveNpuSettings) {
  ASSERT_OK_AND_ASSIGN(ModelAssets assets, ModelAssets::Create("/dummy/path"));

  ASSERT_OK_AND_ASSIGN(
      LlmExecutorSettings settings,
      LlmExecutorSettings::CreateDefault(assets, Backend::NPU));

  auto initial_npu_config_status = settings.GetBackendConfig<NpuConfig>();
  ASSERT_OK(initial_npu_config_status);
  EXPECT_FALSE(initial_npu_config_status->enable_neon_for_npu_greedy_sampling
                   .has_value());
  EXPECT_FALSE(initial_npu_config_status->use_hw_masking_for_npu.has_value());
  EXPECT_FALSE(
      initial_npu_config_status->use_hw_cache_update_for_npu.has_value());
  EXPECT_FALSE(initial_npu_config_status->use_hw_ple_for_npu.has_value());
  EXPECT_FALSE(
      initial_npu_config_status->enable_npu_non_greedy_sampling.has_value());

  proto::LlmNpuExecutorMetadata metadata;
  metadata.set_enable_neon_for_npu_greedy_sampling(true);
  metadata.set_use_hw_masking_for_npu(false);
  metadata.set_use_hw_cache_update_for_npu(true);
  metadata.set_use_hw_ple_for_npu(false);
  metadata.set_enable_npu_non_greedy_sampling(true);

  ASSERT_OK(settings.ResolveNpuSettings(metadata));

  auto resolved_npu_config_status = settings.GetBackendConfig<NpuConfig>();
  ASSERT_OK(resolved_npu_config_status);
  EXPECT_TRUE(
      resolved_npu_config_status->enable_neon_for_npu_greedy_sampling.value_or(
          false));
  EXPECT_FALSE(
      resolved_npu_config_status->use_hw_masking_for_npu.value_or(true));
  EXPECT_TRUE(
      resolved_npu_config_status->use_hw_cache_update_for_npu.value_or(false));
  EXPECT_FALSE(resolved_npu_config_status->use_hw_ple_for_npu.value_or(true));
  EXPECT_TRUE(
      resolved_npu_config_status->enable_npu_non_greedy_sampling.value_or(
          false));

  ASSERT_OK_AND_ASSIGN(
      LlmExecutorSettings settings_user,
      LlmExecutorSettings::CreateDefault(assets, Backend::NPU));

  NpuConfig user_config;
  user_config.enable_neon_for_npu_greedy_sampling = false;
  user_config.use_hw_masking_for_npu = true;
  user_config.enable_npu_non_greedy_sampling = false;
  settings_user.SetBackendConfig(user_config);

  ASSERT_OK(settings_user.ResolveNpuSettings(metadata));

  auto resolved_user_status = settings_user.GetBackendConfig<NpuConfig>();
  ASSERT_OK(resolved_user_status);
  EXPECT_FALSE(
      resolved_user_status->enable_neon_for_npu_greedy_sampling.value_or(true));
  EXPECT_TRUE(resolved_user_status->use_hw_masking_for_npu.value_or(false));
  EXPECT_TRUE(
      resolved_user_status->use_hw_cache_update_for_npu.value_or(false));
  EXPECT_FALSE(resolved_user_status->use_hw_ple_for_npu.value_or(true));
  EXPECT_FALSE(
      resolved_user_status->enable_npu_non_greedy_sampling.value_or(true));
}

TEST(LlmExecutorConfigTest, ResolveNpuSettingsLeavesAbsentFieldsUnset) {
  ASSERT_OK_AND_ASSIGN(ModelAssets assets, ModelAssets::Create("/dummy/path"));
  ASSERT_OK_AND_ASSIGN(
      LlmExecutorSettings settings,
      LlmExecutorSettings::CreateDefault(assets, Backend::NPU));

  proto::LlmNpuExecutorMetadata metadata;
  metadata.set_use_hw_cache_update_for_npu(true);

  ASSERT_OK(settings.ResolveNpuSettings(metadata));

  ASSERT_OK_AND_ASSIGN(NpuConfig config,
                       settings.GetBackendConfig<NpuConfig>());
  EXPECT_EQ(config.use_hw_cache_update_for_npu, true);
  EXPECT_FALSE(config.enable_neon_for_npu_greedy_sampling.has_value());
  EXPECT_FALSE(config.use_hw_masking_for_npu.has_value());
  EXPECT_FALSE(config.use_hw_ple_for_npu.has_value());
  EXPECT_FALSE(config.enable_npu_non_greedy_sampling.has_value());
}

TEST(LlmExecutorConfigTest, ResolveNpuSettingsFailsForNonNpuBackend) {
  ASSERT_OK_AND_ASSIGN(ModelAssets assets, ModelAssets::Create("/dummy/path"));
  ASSERT_OK_AND_ASSIGN(
      LlmExecutorSettings settings,
      LlmExecutorSettings::CreateDefault(assets, Backend::CPU));

  proto::LlmNpuExecutorMetadata metadata;
  metadata.set_use_hw_masking_for_npu(true);

  EXPECT_THAT(settings.ResolveNpuSettings(metadata),
              StatusIs(absl::StatusCode::kFailedPrecondition));
}

}  // namespace
}  // namespace litert::lm
