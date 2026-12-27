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

#include "omni/text2image/flux3/flux3_factory.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "google/protobuf/any.pb.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/log/log_entry.h"  // from @com_google_absl
#include "absl/log/log_sink.h"  // from @com_google_absl
#include "absl/log/log_sink_registry.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "litert/cc/litert_environment.h"  // from @litert
#include "omni/base/io_types.h"
#include "omni/base/model_resources.h"
#include "omni/base/model_utils.h"
#include "omni/base/nvidia_npu.h"
#include "omni/omni_engine.h"
#include "omni/omni_registry.h"
#include "omni/omni_session.h"
#include "omni/testing/test_bundle_utils.h"
#include "omni/text2image/flux3/flux3_image_klein.pb.h"
#include "omni/text2image/flux3/flux3_model_config.h"
#include "omni/text2image/t2i_compile_utils.h"
#include "runtime/components/model_resources.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/image_gen_model_type.pb.h"
#include "runtime/proto/text2image_metadata.pb.h"
#include "runtime/proto/text2image_session_config.pb.h"
#include "runtime/util/nvidia_cache_env.h"
#include "schema/core/litertlm_header_schema_generated.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni::text2image {
namespace {

using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::HasSubstr;

constexpr absl::string_view kMinimalHfTokenizerJson = R"({
  "version": "1.0",
  "truncation": null,
  "padding": null,
  "added_tokens": [
    {"id": 0, "content": "<|endoftext|>", "single_word": false,
     "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 1, "content": "<|im_start|>", "single_word": false,
     "lstrip": false, "rstrip": false, "normalized": false, "special": true},
    {"id": 2, "content": "<|im_end|>", "single_word": false,
     "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": null,
  "pre_tokenizer": {"type": "WhitespaceSplit"},
  "post_processor": null,
  "decoder": null,
  "model": {
    "type": "WordLevel",
    "vocab": {
      "<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2,
      "assistant": 3, "user": 4, "fox": 5, "snow": 6
    },
    "unk_token": "<|endoftext|>"
  }
})";

struct SyntheticFlux3Spec {
  int img_size;
  int text_window;
  int te_shards;
  std::vector<int> tap_layers;
  int te_hidden_dim;
  int te_head_dim;
  int dit_dim;
  int txt_mode_shards;
  int img_mode_shards;
  int single_block_shards;
  int default_steps;
};

absl::Status BuildSyntheticFlux3Bundle(const std::filesystem::path& path,
                                       const SyntheticFlux3Spec& spec) {
  const int grid = spec.img_size / 16;
  const int img_tokens = grid * grid;
  const int joint_tokens = spec.text_window + img_tokens;
  constexpr int kPackedCh = 128;
  constexpr int kRopeDim = 16;

  lm::proto::Flux3ImageKlein p;
  p.set_img_size(spec.img_size);
  p.set_packed_ch(kPackedCh);
  p.set_dit_dim(spec.dit_dim);
  p.set_prompt_dim(spec.te_shards * spec.te_hidden_dim);
  for (const int t : spec.tap_layers) {
    p.add_tap_layers(t);
  }
  p.set_text_window(spec.text_window);
  p.set_pad_multiple(8);
  p.set_pad_position_id(1);
  p.set_pad_token_id(0);
  p.set_prompt_prefix("user\n");
  p.add_prefix_token_ids(1);
  p.add_suffix_token_ids(2);
  p.add_suffix_token_ids(1);
  p.add_suffix_token_ids(3);
  p.set_default_steps(spec.default_steps);
  p.set_flow_shift(6.93f);
  for (const int a : {4, 4, 4, 4}) {
    p.add_rope_axes_dims(a);
  }
  p.set_rope_theta(10000.0f);
  p.set_image_rope_scale(0.5f);
  p.set_text_rope_theta(5000000.0f);
  for (int i = 0; i < kPackedCh; ++i) {
    p.add_latent_bn_scale(1.0f);
    p.add_latent_bn_shift(0.0f);
  }
  p.set_num_text_encoder_shards(spec.te_shards);
  p.set_num_txt_mode_shards(spec.txt_mode_shards);
  p.set_num_img_mode_shards(spec.img_mode_shards);
  p.set_num_single_block_shards(spec.single_block_shards);
  for (int i = 0; i < spec.te_shards; ++i) {
    if (i < 3) {
      p.add_text_encoder_section_names(
          absl::StrCat("tf_lite_text_encoder_", i));
    } else {
      p.add_text_encoder_section_names(absl::StrCat("text_encoder_", i));
    }
  }
  for (int i = 0; i < spec.txt_mode_shards; ++i) {
    p.add_txt_mode_section_names(absl::StrCat("dit_txt_mode_", i));
  }
  for (int i = 0; i < spec.img_mode_shards; ++i) {
    p.add_img_mode_section_names(absl::StrCat("dit_img_mode_", i));
  }
  for (int i = 0; i < spec.single_block_shards; ++i) {
    p.add_single_block_section_names(
        absl::StrCat("tf_lite_diffusion_transformer_single_block_", i));
  }
  p.set_dit_initial_section_name("tf_lite_diffusion_transformer_initial");
  p.set_dit_final_section_name("tf_lite_diffusion_transformer_final");
  p.set_vae_decoder_section_name("tf_lite_image_decoder");
  p.set_text_embed_table_key("qwen3_vl_embed_fp16.bin");

  lm::proto::Text2ImageMetadata meta;
  if (!meta.mutable_image_gen_model_type()
           ->mutable_custom_model()
           ->PackFrom(p)) {
    return absl::InternalError("Failed to pack Flux3ImageKlein.");
  }

  const std::string te_tflite = BuildMinimalTfliteModelBuffer(
      {TestTensorSpec{.name = "args_0",
                      .dims = {1, spec.text_window, spec.te_hidden_dim}},
       TestTensorSpec{.name = "args_1",
                      .dims = {1, 1, spec.text_window, spec.text_window}},
       TestTensorSpec{.name = "args_2",
                      .dims = {1, spec.text_window, spec.te_head_dim}},
       TestTensorSpec{.name = "args_3",
                      .dims = {1, spec.text_window, spec.te_head_dim}}},
      {TestTensorSpec{.name = "output_0",
                      .dims = {1, spec.text_window, spec.te_hidden_dim}}});

  const std::string init_tflite = BuildMinimalTfliteModelBuffer(
      {TestTensorSpec{.name = "args_0", .dims = {1, img_tokens, kPackedCh}},
       TestTensorSpec{.name = "args_1",
                      .dims = {1, spec.text_window,
                               spec.te_shards * spec.te_hidden_dim}},
       TestTensorSpec{.name = "args_2", .dims = {1}},
       TestTensorSpec{.name = "args_3", .dims = {1}}},
      {TestTensorSpec{.name = "output_0",
                      .dims = {1, img_tokens, spec.dit_dim}},
       TestTensorSpec{.name = "output_1",
                      .dims = {1, spec.text_window, spec.dit_dim}},
       TestTensorSpec{.name = "output_2", .dims = {1, 1, 3 * spec.dit_dim}},
       TestTensorSpec{.name = "output_3", .dims = {1, 1, 3 * spec.dit_dim}},
       TestTensorSpec{.name = "output_4", .dims = {1, 1, 3 * spec.dit_dim}},
       TestTensorSpec{.name = "output_5", .dims = {1, 1, 3 * spec.dit_dim}},
       TestTensorSpec{.name = "output_6", .dims = {1, 1, spec.dit_dim}}});

  const std::string txt_tflite = BuildMinimalTfliteModelBuffer(
      {TestTensorSpec{.name = "args_0",
                      .dims = {1, spec.text_window, spec.dit_dim}},
       TestTensorSpec{.name = "args_1", .dims = {1, 1, 3 * spec.dit_dim}},
       TestTensorSpec{.name = "args_2",
                      .dims = {1, spec.text_window, 1, kRopeDim}},
       TestTensorSpec{.name = "args_3",
                      .dims = {1, spec.text_window, 1, kRopeDim}},
       TestTensorSpec{.name = "args_4", .dims = {1, 1, 1, spec.text_window}}},
      {TestTensorSpec{.name = "output_0",
                      .dims = {1, spec.text_window, spec.dit_dim}}});

  const std::string img_tflite = BuildMinimalTfliteModelBuffer(
      {TestTensorSpec{.name = "args_0", .dims = {1, img_tokens, spec.dit_dim}},
       TestTensorSpec{.name = "args_1", .dims = {1, 1, 3 * spec.dit_dim}},
       TestTensorSpec{.name = "args_2", .dims = {1, img_tokens, 1, kRopeDim}},
       TestTensorSpec{.name = "args_3", .dims = {1, img_tokens, 1, kRopeDim}}},
      {TestTensorSpec{.name = "output_0",
                      .dims = {1, img_tokens, spec.dit_dim}}});

  const std::string sgl_tflite = BuildMinimalTfliteModelBuffer(
      {TestTensorSpec{.name = "args_0", .dims = {1, img_tokens, spec.dit_dim}},
       TestTensorSpec{.name = "args_1",
                      .dims = {1, spec.text_window, spec.dit_dim}},
       TestTensorSpec{.name = "args_2", .dims = {1, 1, 3 * spec.dit_dim}},
       TestTensorSpec{.name = "args_3", .dims = {1, 1, 3 * spec.dit_dim}},
       TestTensorSpec{.name = "args_4", .dims = {1, joint_tokens, 1, kRopeDim}},
       TestTensorSpec{.name = "args_5", .dims = {1, joint_tokens, 1, kRopeDim}},
       TestTensorSpec{.name = "args_6", .dims = {1, 1, 1, joint_tokens}}},
      {TestTensorSpec{.name = "output_0",
                      .dims = {1, img_tokens, spec.dit_dim}},
       TestTensorSpec{.name = "output_1",
                      .dims = {1, spec.text_window, spec.dit_dim}}});

  const std::string final_tflite = BuildMinimalTfliteModelBuffer(
      {TestTensorSpec{.name = "args_0", .dims = {1, img_tokens, spec.dit_dim}},
       TestTensorSpec{.name = "args_1", .dims = {1, 1, spec.dit_dim}}},
      {TestTensorSpec{.name = "output_0", .dims = {1, img_tokens, kPackedCh}}});

  const std::string vae_tflite = BuildMinimalTfliteModelBuffer(
      {TestTensorSpec{.name = "args_0", .dims = {1, 32, 2 * grid, 2 * grid}}},
      {TestTensorSpec{.name = "output_0",
                      .dims = {1, 3, spec.img_size, spec.img_size}}});

  auto tok_sec = MakeZlibTokenizerSection(
      lm::schema::AnySectionDataType_HF_Tokenizer_Zlib,
      kMinimalHfTokenizerJson);
  if (!tok_sec.ok()) return tok_sec.status();

  std::vector<TestBundleSection> sections;
  sections.push_back(TestBundleSection{
      .data_type = lm::schema::AnySectionDataType_Text2ImageMetadataProto,
      .bytes = meta.SerializeAsString(),
  });
  sections.push_back(*std::move(tok_sec));
  sections.push_back(MakeGenericBinarySection(
      "qwen3_vl_embed_fp16.bin",
      std::string(static_cast<size_t>(16) * spec.te_hidden_dim * 2, '\0')));
  for (int i = 0; i < spec.te_shards; ++i) {
    if (i < 3) {
      sections.push_back(MakeTfLiteModelSection(
          absl::StrCat("tf_lite_text_encoder_", i), te_tflite));
    } else {
      sections.push_back(MakeGenericBinarySection(
          absl::StrCat("text_encoder_", i), te_tflite));
    }
  }
  sections.push_back(MakeTfLiteModelSection(
      "tf_lite_diffusion_transformer_initial", init_tflite));
  for (int i = 0; i < spec.txt_mode_shards; ++i) {
    sections.push_back(
        MakeGenericBinarySection(absl::StrCat("dit_txt_mode_", i), txt_tflite));
  }
  for (int i = 0; i < spec.img_mode_shards; ++i) {
    sections.push_back(
        MakeGenericBinarySection(absl::StrCat("dit_img_mode_", i), img_tflite));
  }
  for (int i = 0; i < spec.single_block_shards; ++i) {
    sections.push_back(MakeTfLiteModelSection(
        absl::StrCat("tf_lite_diffusion_transformer_single_block_", i),
        sgl_tflite));
  }
  sections.push_back(MakeTfLiteModelSection(
      "tf_lite_diffusion_transformer_final", final_tflite));
  sections.push_back(
      MakeTfLiteModelSection("tf_lite_image_decoder", vae_tflite));
  return WriteLitertLmTestBundle(path, sections);
}

class CapturingLogSink : public absl::LogSink {
 public:
  void Send(const absl::LogEntry& entry) override {
    absl::MutexLock lock(mu_);
    messages_.emplace_back(entry.text_message());
  }

  std::vector<std::string> Messages() const {
    absl::MutexLock lock(mu_);
    return messages_;
  }

 private:
  mutable absl::Mutex mu_;
  std::vector<std::string> messages_ ABSL_GUARDED_BY(mu_);
};

TEST(Flux3FactoryTest, EndToEndSyntheticRunsFourTapAndEightTapConfigs) {
  const std::filesystem::path dir =
      std::filesystem::path(::testing::TempDir()) / "flux3_e2e_synth";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  absl::Cleanup rm_dir = [&] { std::filesystem::remove_all(dir); };

  // Verify `flux3-klein` is registered as a Text2Image model.
  ASSERT_OK_AND_ASSIGN(OmniRegistry::RegisteredModel reg,
                       OmniRegistry::Get().GetRegisteredModel("flux3-klein"));
  EXPECT_EQ(reg.metadata_proto_type_id, "litert.lm.proto.Text2ImageMetadata");

  const std::vector<SyntheticFlux3Spec> specs = {
      // Config A: 4 taps, 16-token window, 13 graphs.
      {.img_size = 32,
       .text_window = 16,
       .te_shards = 4,
       .tap_layers = {1, 2, 3, 4},
       .te_hidden_dim = 4,
       .te_head_dim = 8,
       .dit_dim = 8,
       .txt_mode_shards = 2,
       .img_mode_shards = 2,
       .single_block_shards = 2,
       .default_steps = 2},
      // Config B: 8 taps [4..32], 80-token window, 17 graphs.
      {.img_size = 32,
       .text_window = 80,
       .te_shards = 8,
       .tap_layers = {4, 8, 12, 16, 20, 24, 28, 32},
       .te_hidden_dim = 4,
       .te_head_dim = 8,
       .dit_dim = 8,
       .txt_mode_shards = 2,
       .img_mode_shards = 2,
       .single_block_shards = 2,
       .default_steps = 2},
  };

  for (size_t idx = 0; idx < specs.size(); ++idx) {
    const std::filesystem::path bundle =
        dir / absl::StrCat("flux3_cfg_", idx, ".litertlm");
    ASSERT_OK(BuildSyntheticFlux3Bundle(bundle, specs[idx]));

    OmniEngine::Settings settings;
    settings.backend = OmniEngine::Settings::Backend::kCpu;
    settings.cache_dir = ":nocache";
    settings.model_path = bundle.string();

    lm::proto::Text2ImageSessionConfig session_cfg;
    const uint64_t initial_seed = (idx == 0) ? 42 : 0;
    session_cfg.set_seed(initial_seed);

    ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<OmniEngine> engine,
        OmniEngine::Create("flux3-klein", settings, &session_cfg));
    auto input_source = std::make_unique<PushInputSource>();
    PushInputSource* raw_in = input_source.get();
    ASSERT_OK_AND_ASSIGN(std::unique_ptr<OmniSession> session,
                         engine->CreateSession(std::move(input_source)));

    ASSERT_OK(raw_in->PushInput(OmniSession::TextInput{.text = "fox snow"}));
    if (idx == 0) {
      ImageGenInputMetadata next_meta;
      next_meta.num_inference_steps = specs[idx].default_steps;
      next_meta.seed = 43;
      next_meta.has_explicit_seed = true;
      ASSERT_OK(raw_in->PushInput(next_meta));
      ASSERT_OK(raw_in->PushInput(OmniSession::TextInput{.text = "snow fox"}));
    }
    raw_in->Finish();

    ASSERT_OK_AND_ASSIGN(Output out, session->ProcessNext());
    ASSERT_TRUE(std::holds_alternative<ImageOutput>(out));
    const auto& img = std::get<ImageOutput>(out);
    EXPECT_EQ(img.width, specs[idx].img_size);
    EXPECT_EQ(img.height, specs[idx].img_size);
    ASSERT_TRUE(img.timing.has_value());
    EXPECT_EQ(img.timing->img_size, specs[idx].img_size);
    EXPECT_EQ(img.timing->steps, specs[idx].default_steps);
    EXPECT_EQ(img.timing->seed, initial_seed);
    EXPECT_EQ(img.timing->denoise_step_ms.size(), specs[idx].default_steps);

    if (idx == 0) {
      ASSERT_OK_AND_ASSIGN(Output out2, session->ProcessNext());
      ASSERT_TRUE(std::holds_alternative<ImageOutput>(out2));
      const auto& img2 = std::get<ImageOutput>(out2);
      ASSERT_TRUE(img2.timing.has_value());
      EXPECT_EQ(img2.timing->img_size, specs[idx].img_size);
      EXPECT_EQ(img2.timing->steps, specs[idx].default_steps);
      EXPECT_EQ(img2.timing->seed, 43);
      EXPECT_EQ(img2.timing->denoise_step_ms.size(), specs[idx].default_steps);
    }
  }
}

TEST(Flux3FactoryTest, NvidiaNpuStrictCompilePolicyCacheAndSizeChecks) {
  const std::filesystem::path dir =
      std::filesystem::path(::testing::TempDir()) / "flux3_nv_factory_test";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir / "libs");
  std::filesystem::create_directories(dir / "cache");
  absl::Cleanup rm_dir = [&] { std::filesystem::remove_all(dir); };
  {
    std::ofstream f(dir / "libs" / "libLiteRtDispatch_Nvidia.so");
    f << "stub";
  }

  const std::filesystem::path bundle = dir / "flux3_tiny.litertlm";
  ASSERT_OK(BuildSyntheticFlux3Bundle(
      bundle, {.img_size = 32,
               .text_window = 16,
               .te_shards = 4,
               .tap_layers = {1, 2, 3, 4},
               .te_hidden_dim = 4,
               .te_head_dim = 8,
               .dit_dim = 8,
               .txt_mode_shards = 2,
               .img_mode_shards = 2,
               .single_block_shards = 2,
               .default_steps = 16}));

  auto env_or = Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  auto shared_env = std::make_shared<Environment>(std::move(*env_or));
  ASSERT_OK_AND_ASSIGN(auto lm_res, CreateLmModelResources(bundle.string()));

  // 1. Mismatched --img_size fails BEFORE any compile call.
  {
    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(lm_res);
    Flux3ModelConfig cfg;
    lm::proto::Text2ImageSessionConfig sc;
    sc.set_width(512);
    sc.set_height(512);
    int compiles = 0;
    EXPECT_THAT(
        InitFlux3ResourcesForTesting(
            cfg, bundle.string(), (dir / "cache").string(), lm::Backend::NPU, 1,
            *shared_env, *resources, (dir / "libs").string(),
            /*npu_allow_cpu_fallback=*/false,
            [&](::litert::Environment&, const ModelOptions&, absl::string_view,
                absl::string_view, ModelResources&) -> absl::StatusOr<bool> {
              ++compiles;
              return true;
            },
            &sc),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 AllOf(HasSubstr("512"), HasSubstr("32"))));
    EXPECT_EQ(compiles, 0);
  }

  // 2. `:nocache` is rejected on NVIDIA NPU before compiling any graph.
  {
    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(lm_res);
    Flux3ModelConfig cfg;
    int compiles = 0;
    EXPECT_THAT(
        InitFlux3ResourcesForTesting(
            cfg, bundle.string(), ":nocache", lm::Backend::NPU, 1, *shared_env,
            *resources, (dir / "libs").string(),
            /*npu_allow_cpu_fallback=*/false,
            [&](::litert::Environment&, const ModelOptions&, absl::string_view,
                absl::string_view, ModelResources&) -> absl::StatusOr<bool> {
              ++compiles;
              return true;
            }),
        StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("cache")));
    EXPECT_EQ(compiles, 0);
  }

  // 3. Strict NVIDIA NPU compiles all 13 graphs under diffusion policy and
  // emits OMNI_NPU_GRAPH for each; restores policy env var afterwards.
  {
    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(lm_res);
    Flux3ModelConfig cfg;
    CapturingLogSink sink;
    absl::AddLogSink(&sink);
    absl::Cleanup rm_sink = [&] { absl::RemoveLogSink(&sink); };
    std::vector<std::string> compiled_names;
    ASSERT_OK(InitFlux3ResourcesForTesting(
        cfg, bundle.string(), (dir / "cache").string(), lm::Backend::NPU, 1,
        *shared_env, *resources, (dir / "libs").string(),
        /*npu_allow_cpu_fallback=*/false,
        [&](::litert::Environment&, const ModelOptions& opts, absl::string_view,
            absl::string_view name, ModelResources&) -> absl::StatusOr<bool> {
          lm::NvidiaEnvMutex().AssertHeld();
          const std::optional<std::string> pol = lm::GetNvidiaEnvValueLocked(
              "LITERT_NVIDIA_TENSORRT_PARTITION_POLICY");
          EXPECT_TRUE(pol.has_value());
          if (pol.has_value()) {
            EXPECT_EQ(*pol, "diffusion");
          }
          EXPECT_TRUE(opts.npu_require_full_acceleration);
          compiled_names.emplace_back(name);
          return true;
        }));
    EXPECT_EQ(compiled_names.size(), 13);
    EXPECT_FALSE(
        lm::GetNvidiaEnvValue("LITERT_NVIDIA_TENSORRT_PARTITION_POLICY")
            .has_value());
    int npu_graph_lines = 0;
    for (const std::string& msg : sink.Messages()) {
      if (absl::StrContains(msg, "OMNI_NPU_GRAPH") &&
          absl::StrContains(msg, "\"fully_accelerated\":true")) {
        ++npu_graph_lines;
      }
    }
    EXPECT_EQ(npu_graph_lines, 13);
  }

  // 4. Partial acceleration fails strictly unless --npu_allow_cpu_fallback.
  {
    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(lm_res);
    Flux3ModelConfig cfg;
    EXPECT_THAT(
        InitFlux3ResourcesForTesting(
            cfg, bundle.string(), (dir / "cache").string(), lm::Backend::NPU, 1,
            *shared_env, *resources, (dir / "libs").string(),
            /*npu_allow_cpu_fallback=*/false,
            [&](::litert::Environment&, const ModelOptions&, absl::string_view,
                absl::string_view, ModelResources&) -> absl::StatusOr<bool> {
              return false;
            }),
        StatusIs(absl::StatusCode::kFailedPrecondition,
                 HasSubstr("--npu_allow_cpu_fallback")));

    auto fallback_res = std::make_shared<ModelResources>(shared_env);
    fallback_res->SetLmModelResources(lm_res);
    Flux3ModelConfig fallback_cfg;
    EXPECT_OK(InitFlux3ResourcesForTesting(
        fallback_cfg, bundle.string(), (dir / "cache").string(),
        lm::Backend::NPU, 1, *shared_env, *fallback_res,
        (dir / "libs").string(), /*npu_allow_cpu_fallback=*/true,
        [&](::litert::Environment&, const ModelOptions&, absl::string_view,
            absl::string_view, ModelResources&) -> absl::StatusOr<bool> {
          return false;
        }));
  }

  // 5. LITERT_NVIDIA_OMNI_STAGE_ENV scopes per stage across FLUX.3 resource
  // names (`text_encoder_*`, `dit_*`, `vae_decoder`), restores caller-set
  // values after each compile and on error, and rejects malformed specs.
  {
    constexpr absl::string_view kActVar =
        "LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS";
    constexpr absl::string_view kIslVar =
        "LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ISLANDS";
    constexpr absl::string_view kTeVar =
        "LITERT_NVIDIA_TENSORRT_TEST_FLUX3_TE";
    constexpr absl::string_view kStageKey = kNvidiaOmniStageEnvVar;
    auto read_opt = [](absl::string_view key) -> std::optional<std::string> {
      return lm::GetNvidiaEnvValue(key);
    };
    auto read_opt_locked =
        [](absl::string_view key) -> std::optional<std::string> {
      lm::NvidiaEnvMutex().AssertHeld();
      return lm::GetNvidiaEnvValueLocked(key);
    };
    auto restore_opt = [](absl::string_view key,
                          const std::optional<std::string>& val) {
      if (val.has_value()) {
        lm::SetNvidiaEnvValue(key, *val);
      } else {
        lm::UnsetNvidiaEnvValue(key);
      }
    };
    const auto orig_stage = read_opt(kStageKey);
    const auto orig_act = read_opt(kActVar);
    const auto orig_isl = read_opt(kIslVar);
    const auto orig_te = read_opt(kTeVar);
    absl::Cleanup restore_stage_env = [&] {
      restore_opt(kStageKey, orig_stage);
      restore_opt(kActVar, orig_act);
      restore_opt(kIslVar, orig_isl);
      restore_opt(kTeVar, orig_te);
    };

    lm::SetNvidiaEnvValue(kActVar, "caller_flux3");
    lm::UnsetNvidiaEnvValue(kIslVar);
    lm::UnsetNvidiaEnvValue(kTeVar);
    lm::SetNvidiaEnvValue(
        kStageKey,
        "textenc:LITERT_NVIDIA_TENSORRT_TEST_FLUX3_TE=1;"
        "dit:LITERT_NVIDIA_TENSORRT_FP16_ACTIVATIONS=bf16;"
        "vae:LITERT_NVIDIA_TENSORRT_DIFFUSION_FP16_ISLANDS=1");

    auto resources = std::make_shared<ModelResources>(shared_env);
    resources->SetLmModelResources(lm_res);
    Flux3ModelConfig cfg;
    int seen_te = 0;
    int seen_dit = 0;
    int seen_vae = 0;
    ASSERT_OK(InitFlux3ResourcesForTesting(
        cfg, bundle.string(), (dir / "cache").string(), lm::Backend::NPU, 1,
        *shared_env, *resources, (dir / "libs").string(),
        /*npu_allow_cpu_fallback=*/false,
        [&](::litert::Environment&, const ModelOptions&, absl::string_view,
            absl::string_view name, ModelResources&) -> absl::StatusOr<bool> {
          if (absl::StartsWith(name, "text_encoder_")) {
            ++seen_te;
            EXPECT_EQ(read_opt_locked(kTeVar), "1");
            EXPECT_EQ(read_opt_locked(kActVar), "caller_flux3");
            EXPECT_EQ(read_opt_locked(kIslVar), std::nullopt);
          } else if (absl::StartsWith(name, "dit_")) {
            ++seen_dit;
            EXPECT_EQ(read_opt_locked(kTeVar), std::nullopt);
            EXPECT_EQ(read_opt_locked(kActVar), "bf16");
            EXPECT_EQ(read_opt_locked(kIslVar), std::nullopt);
          } else if (name == "vae_decoder") {
            ++seen_vae;
            EXPECT_EQ(read_opt_locked(kTeVar), std::nullopt);
            EXPECT_EQ(read_opt_locked(kActVar), "caller_flux3");
            EXPECT_EQ(read_opt_locked(kIslVar), "1");
          } else {
            ADD_FAILURE() << "Unexpected FLUX.3 resource name: " << name;
          }
          return true;
        }));
    EXPECT_EQ(seen_te, 4);
    EXPECT_EQ(seen_dit, 8);
    EXPECT_EQ(seen_vae, 1);
    EXPECT_EQ(read_opt(kActVar), "caller_flux3");
    EXPECT_EQ(read_opt(kIslVar), std::nullopt);
    EXPECT_EQ(read_opt(kTeVar), std::nullopt);

    // Malformed stage env rejects before any FLUX.3 graph compiles.
    lm::SetNvidiaEnvValue(kStageKey, "badstage:LITERT_NVIDIA_TENSORRT_FOO=1");
    auto err_res = std::make_shared<ModelResources>(shared_env);
    err_res->SetLmModelResources(lm_res);
    Flux3ModelConfig err_cfg;
    int compiles = 0;
    EXPECT_THAT(
        InitFlux3ResourcesForTesting(
            err_cfg, bundle.string(), (dir / "cache").string(),
            lm::Backend::NPU, 1, *shared_env, *err_res, (dir / "libs").string(),
            /*npu_allow_cpu_fallback=*/false,
            [&](::litert::Environment&, const ModelOptions&, absl::string_view,
                absl::string_view, ModelResources&) -> absl::StatusOr<bool> {
              ++compiles;
              return true;
            }),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 HasSubstr("LITERT_NVIDIA_OMNI_STAGE_ENV")));
    EXPECT_EQ(compiles, 0);
  }
}

TEST(Flux3FactoryTest, CallerMetadataOverrideSurvivesFactoryAndErrorsPropagate) {
  const std::filesystem::path dir =
      std::filesystem::path(::testing::TempDir()) / "flux3_meta_override_test";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir / "empty");
  std::filesystem::create_directories(dir / "libs");
  absl::Cleanup rm_dir = [&] { std::filesystem::remove_all(dir); };
  {
    std::ofstream f(dir / "libs" / "libLiteRtDispatch_Nvidia.so");
    f << "stub";
  }

  const SyntheticFlux3Spec spec = {
      .img_size = 32,
      .text_window = 16,
      .te_shards = 4,
      .tap_layers = {1, 2, 3, 4},
      .te_hidden_dim = 4,
      .te_head_dim = 8,
      .dit_dim = 8,
      .txt_mode_shards = 2,
      .img_mode_shards = 2,
      .single_block_shards = 2,
      .default_steps = 2,
  };
  const std::filesystem::path bundle = dir / "flux3_override.litertlm";
  ASSERT_OK(BuildSyntheticFlux3Bundle(bundle, spec));

  // Build caller metadata override with default_steps = 3 (bundle embeds 2).
  ASSERT_OK_AND_ASSIGN(auto lm_res, CreateLmModelResources(bundle.string()));
  ASSERT_OK_AND_ASSIGN(const lm::proto::Text2ImageMetadata* embedded,
                       lm_res->GetText2ImageMetadata());
  lm::proto::Text2ImageMetadata override_meta = *embedded;
  lm::proto::Flux3ImageKlein override_proto;
  ASSERT_TRUE(override_meta.image_gen_model_type()
                  .custom_model()
                  .UnpackTo(&override_proto));
  override_proto.set_default_steps(3);
  ASSERT_TRUE(override_meta.mutable_image_gen_model_type()
                  ->mutable_custom_model()
                  ->PackFrom(override_proto));

  OmniEngine::Settings settings;
  settings.backend = OmniEngine::Settings::Backend::kCpu;
  settings.cache_dir = ":nocache";
  settings.model_path = bundle.string();

  ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<OmniEngine> engine,
      OmniEngine::Create("flux3-klein", settings, /*session_config=*/nullptr,
                         &override_meta));
  auto input_source = std::make_unique<PushInputSource>();
  PushInputSource* raw_in = input_source.get();
  ASSERT_OK_AND_ASSIGN(std::unique_ptr<OmniSession> session,
                       engine->CreateSession(std::move(input_source)));
  ASSERT_OK(raw_in->PushInput(OmniSession::TextInput{.text = "fox snow"}));
  raw_in->Finish();
  ASSERT_OK_AND_ASSIGN(Output out, session->ProcessNext());
  ASSERT_TRUE(std::holds_alternative<ImageOutput>(out));
  const auto& img = std::get<ImageOutput>(out);
  ASSERT_TRUE(img.timing.has_value());
  EXPECT_EQ(img.timing->steps, 3);
  EXPECT_EQ(img.timing->denoise_step_ms.size(), 3);

  // Caller supplying a wrong built-in model_type arm is rejected instead of
  // being silently overwritten by embedded bundle metadata.
  lm::proto::Text2ImageMetadata wrong_model_meta;
  wrong_model_meta.mutable_image_gen_model_type()->mutable_flux2_klein();
  EXPECT_THAT(
      OmniEngine::Create("flux3-klein", settings, /*session_config=*/nullptr,
                         &wrong_model_meta),
      StatusIs(absl::StatusCode::kInvalidArgument));

  // Missing bundle returns NotFoundError (not InvalidArgumentError).
  OmniEngine::Settings missing_settings;
  missing_settings.model_path = (dir / "empty").string();
  missing_settings.cache_dir = ":nocache";
  EXPECT_THAT(OmniEngine::Create("flux3-klein", missing_settings),
              StatusIs(absl::StatusCode::kNotFound));

  // Unwritable explicit cache dir on NVIDIA NPU propagates PermissionDenied.
  OmniEngine::Settings npu_settings;
  npu_settings.model_path = bundle.string();
  npu_settings.backend = OmniEngine::Settings::Backend::kNpu;
  npu_settings.litert_dispatch_lib_dir = (dir / "libs").string();
  npu_settings.cache_dir = "/non/existent/cache/dir";
  EXPECT_THAT(OmniEngine::Create("flux3-klein", npu_settings),
              StatusIs(absl::StatusCode::kPermissionDenied));
}

TEST(Flux3FactoryTest, LoadT2iShardBufferPropagatesNonNotFoundErrors) {
  class StubLmModelResources final : public lm::ModelResources {
   public:
    using lm::ModelResources::GetTFLiteModelBuffer;
    absl::StatusOr<std::unique_ptr<lm::Tokenizer>> GetTokenizer() override {
      return absl::UnimplementedError("unused");
    }
    absl::StatusOr<const lm::proto::LlmMetadata*> GetLlmMetadata() override {
      return absl::UnimplementedError("unused");
    }
    absl::StatusOr<absl::string_view> GetTFLiteModelBuffer(
        absl::string_view) override {
      return tflite_result_;
    }
    absl::StatusOr<absl::string_view> GetGenericBinaryDataBuffer(
        absl::string_view) override {
      ++generic_calls_;
      return generic_result_;
    }
    void SetTfliteResult(absl::StatusOr<absl::string_view> r) {
      tflite_result_ = std::move(r);
    }
    void SetGenericResult(absl::StatusOr<absl::string_view> r) {
      generic_result_ = std::move(r);
    }
    int generic_calls() const { return generic_calls_; }

   private:
    absl::StatusOr<absl::string_view> tflite_result_ =
        absl::NotFoundError("missing tflite");
    absl::StatusOr<absl::string_view> generic_result_ =
        absl::NotFoundError("missing generic");
    int generic_calls_ = 0;
  };

  // Non-NotFound error on TFLiteModel propagates without falling through to
  // GenericBinaryData.
  {
    StubLmModelResources stub;
    stub.SetTfliteResult(absl::DataLossError("corrupt bundle"));
    stub.SetGenericResult("fallback_bytes");
    EXPECT_THAT(LoadT2iShardBuffer(stub, "dit_0"),
                StatusIs(absl::StatusCode::kDataLoss));
    EXPECT_EQ(stub.generic_calls(), 0);
  }
  // Non-NotFound error on GenericBinaryData propagates instead of NotFound.
  {
    StubLmModelResources stub;
    stub.SetGenericResult(absl::InternalError("mmap failed"));
    EXPECT_THAT(LoadT2iShardBuffer(stub, "dit_0"),
                StatusIs(absl::StatusCode::kInternal));
    EXPECT_EQ(stub.generic_calls(), 1);
  }
  // NotFound on both returns NotFound.
  {
    StubLmModelResources stub;
    EXPECT_THAT(LoadT2iShardBuffer(stub, "dit_0"),
                StatusIs(absl::StatusCode::kNotFound));
    EXPECT_EQ(stub.generic_calls(), 1);
  }
}

}  // namespace
}  // namespace litert::omni::text2image
