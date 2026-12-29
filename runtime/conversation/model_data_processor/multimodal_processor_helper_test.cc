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

#include "runtime/conversation/model_data_processor/multimodal_processor_helper.h"

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/strings/escaping.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "litert/cc/litert_layout.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/conversation/model_data_processor/data_utils.h"
#include "runtime/conversation/model_data_processor/test_utils.h"
#include "runtime/engine/io_types.h"
#include "runtime/util/test_utils.h"  // NOLINT
#include "support/preprocessor/audio_preprocessor.h"
#include "support/preprocessor/audio_preprocessor_miniaudio.h"
#include "support/preprocessor/image_preprocessor.h"

namespace litert::lm {

using AudioPreprocessorConfig = ::litert::support::AudioPreprocessorConfig;
using AudioPreprocessorMiniAudio =
    ::litert::support::AudioPreprocessorMiniAudio;

namespace {

using json = nlohmann::ordered_json;
using ::testing::ElementsAre;

class MultimodalProcessorHelperTest : public ::testing::Test {
 protected:
  void SetUp() override {
    image_preprocessor_ = ImagePreprocessor::Create();
    ASSERT_NE(image_preprocessor_, nullptr);

    auto audio_prep = AudioPreprocessorMiniAudio::Create(
        AudioPreprocessorConfig::CreateDefaultUsmConfig());
    ASSERT_OK(audio_prep);
    audio_preprocessor_ = std::move(*audio_prep);
  }

  std::unique_ptr<ImagePreprocessor> image_preprocessor_;
  std::unique_ptr<AudioPreprocessor> audio_preprocessor_;
};

TEST_F(MultimodalProcessorHelperTest, ProcessTextOnly) {
  const std::string prompt = "Hello world";
  const json messages = json::array();
  MultimodalPromptProcessingConfig config;
  ImagePreprocessParameter image_params;

  ASSERT_OK_AND_ASSIGN(
      const std::vector<InputData> input_data,
      ProcessMultimodalPrompt(prompt, messages, image_preprocessor_.get(),
                              audio_preprocessor_.get(), config, image_params,
                              /*visual_token_budget=*/std::nullopt,
                              /*dry_run=*/false, FilePathAccess::kAllowed));

  InputText expected_text("Hello world");
  EXPECT_THAT(input_data, ElementsAre(HasInputText(&expected_text)));
}

TEST_F(MultimodalProcessorHelperTest, ProcessImage) {
  std::string image_path = GetImageTestdataPath("apple.bmp");
  const std::string prompt = "Here is an image: <img>. What is it?";
  const json messages =
      json::array({{{"role", "user"},
                    {"content",
                     {{{"type", "text"}, {"text", "Here is an image: "}},
                      {{"type", "image"}, {"path", image_path}},
                      {{"type", "text"}, {"text", ". What is it?"}}}}}});

  MultimodalPromptProcessingConfig config = {
      .delimiter_regex = "(<img>)",
      .image_token_regex = "<img>",
      .boi_token = "<boi>",
      .eoi_token = "<eoi>",
      .image_prefix = "image_prefix_",
      .image_suffix = "_image_suffix",
      .add_image_end = true,
  };
  ImagePreprocessParameter image_params;
  image_params.SetTargetDimensions(Dimensions({1, 224, 128, 3}));

  ASSERT_OK_AND_ASSIGN(
      const std::vector<InputData> input_data,
      ProcessMultimodalPrompt(prompt, messages, image_preprocessor_.get(),
                              audio_preprocessor_.get(), config, image_params,
                              /*visual_token_budget=*/std::nullopt,
                              /*dry_run=*/false, FilePathAccess::kAllowed));

  InputText expected_text1("Here is an image: image_prefix_<boi>");
  ImagePreprocessParameter img_params;
  img_params.SetTargetDimensions(Dimensions({1, 224, 128, 3}));
  ASSERT_OK_AND_ASSIGN(InputImage expected_image,
                       image_preprocessor_->Preprocess(
                           InputImage(ReadFile(image_path)), img_params));
  InputText expected_suffix("_image_suffix");
  InputText expected_rest(". What is it?");

  EXPECT_THAT(
      input_data,
      ElementsAre(HasInputText(&expected_text1), HasInputImage(&expected_image),
                  HasInputImageEnd(), HasInputText(&expected_suffix),
                  HasInputText(&expected_rest)));
}

TEST_F(MultimodalProcessorHelperTest, ProcessAudio) {
  std::string audio_path = GetImageTestdataPath("audio_sample.wav");
  const std::string prompt = "Listen to this: <audio>. Tell me what you heard.";
  const json messages = json::array(
      {{{"role", "user"},
        {"content",
         {{{"type", "text"}, {"text", "Listen to this: "}},
          {{"type", "audio"}, {"path", audio_path}},
          {{"type", "text"}, {"text", ". Tell me what you heard."}}}}}});

  MultimodalPromptProcessingConfig config = {
      .delimiter_regex = "(<audio>)",
      .audio_token_regex = "<audio>",
      .boa_token = "<boa>",
      .eoa_token = "<eoa>",
      .audio_prefix = "audio_prefix_",
      .audio_suffix = "_audio_suffix",
      .add_audio_end = true,
  };
  ImagePreprocessParameter image_params;

  ASSERT_OK_AND_ASSIGN(
      const std::vector<InputData> input_data,
      ProcessMultimodalPrompt(prompt, messages, image_preprocessor_.get(),
                              audio_preprocessor_.get(), config, image_params,
                              /*visual_token_budget=*/std::nullopt,
                              /*dry_run=*/false, FilePathAccess::kAllowed));

  InputText expected_text1("Listen to this: audio_prefix_<boa>");
  ASSERT_OK_AND_ASSIGN(
      InputAudio expected_audio,
      audio_preprocessor_->Preprocess(InputAudio(ReadFile(audio_path))));
  InputText expected_suffix("_audio_suffix");
  InputText expected_rest(". Tell me what you heard.");

  EXPECT_THAT(
      input_data,
      ElementsAre(HasInputText(&expected_text1), HasInputAudio(&expected_audio),
                  HasInputAudioEnd(), HasInputText(&expected_suffix),
                  HasInputText(&expected_rest)));
}

TEST_F(MultimodalProcessorHelperTest, ProcessMultimodal) {
  std::string image_path = GetImageTestdataPath("apple.bmp");
  std::string audio_path = GetImageTestdataPath("audio_sample.wav");
  const std::string prompt = "Show: <img>, Listen: <audio>. Finish.";
  const json messages =
      json::array({{{"role", "user"},
                    {"content",
                     {{{"type", "text"}, {"text", "Show: "}},
                      {{"type", "image"}, {"path", image_path}},
                      {{"type", "text"}, {"text", ", Listen: "}},
                      {{"type", "audio"}, {"path", audio_path}},
                      {{"type", "text"}, {"text", ". Finish."}}}}}});

  MultimodalPromptProcessingConfig config = {
      .delimiter_regex = "(<img>|<audio>)",
      .image_token_regex = "<img>",
      .audio_token_regex = "<audio>",
      .boi_token = "<boi>",
      .eoi_token = "<eoi>",
      .image_prefix = "img_",
      .image_suffix = "_img",
      .add_image_end = false,
      .boa_token = "<boa>",
      .eoa_token = "<eoa>",
      .audio_prefix = "aud_",
      .audio_suffix = "_aud",
      .add_audio_end = true,
  };
  ImagePreprocessParameter image_params;
  image_params.SetTargetDimensions(Dimensions({1, 224, 128, 3}));

  ASSERT_OK_AND_ASSIGN(
      const std::vector<InputData> input_data,
      ProcessMultimodalPrompt(prompt, messages, image_preprocessor_.get(),
                              audio_preprocessor_.get(), config, image_params,
                              /*visual_token_budget=*/std::nullopt,
                              /*dry_run=*/false, FilePathAccess::kAllowed));

  InputText expected_text1("Show: img_<boi>");
  ImagePreprocessParameter img_params;
  img_params.SetTargetDimensions(Dimensions({1, 224, 128, 3}));
  ASSERT_OK_AND_ASSIGN(InputImage expected_image,
                       image_preprocessor_->Preprocess(
                           InputImage(ReadFile(image_path)), img_params));
  InputText expected_img_suffix("_img");
  InputText expected_text2(", Listen: aud_<boa>");
  ASSERT_OK_AND_ASSIGN(
      InputAudio expected_audio,
      audio_preprocessor_->Preprocess(InputAudio(ReadFile(audio_path))));
  InputText expected_aud_suffix("_aud");
  InputText expected_rest(". Finish.");

  EXPECT_THAT(
      input_data,
      ElementsAre(HasInputText(&expected_text1), HasInputImage(&expected_image),
                  HasInputText(&expected_img_suffix),
                  HasInputText(&expected_text2), HasInputAudio(&expected_audio),
                  HasInputAudioEnd(), HasInputText(&expected_aud_suffix),
                  HasInputText(&expected_rest)));
}

TEST_F(MultimodalProcessorHelperTest, ProcessImagePatchify) {
  std::string image_path = GetImageTestdataPath("apple.bmp");
  const std::string prompt = "Here is <img>";
  const json messages =
      json::array({{{"role", "user"},
                    {"content",
                     {{{"type", "text"}, {"text", "Here is "}},
                      {{"type", "image"}, {"path", image_path}}}}}});

  MultimodalPromptProcessingConfig config = {
      .delimiter_regex = "(<img>)",
      .image_token_regex = "<img>",
  };
  ImagePreprocessParameter image_params;
  image_params.SetPatchifyConfig(ImagePreprocessParameter::PatchifyConfig{
      .patch_width = 16,
      .patch_height = 16,
      .max_num_patches = 4,
      .pooling_kernel_size = 2,
  });

  ASSERT_OK_AND_ASSIGN(
      const std::vector<InputData> input_data,
      ProcessMultimodalPrompt(prompt, messages, image_preprocessor_.get(),
                              audio_preprocessor_.get(), config, image_params,
                              /*visual_token_budget=*/std::nullopt,
                              /*dry_run=*/false, FilePathAccess::kAllowed));

  InputText expected_text1("Here is ");
  ImagePreprocessParameter img_params;
  img_params.SetPatchifyConfig(ImagePreprocessParameter::PatchifyConfig{
      .patch_width = 16,
      .patch_height = 16,
      .max_num_patches = 4,
      .pooling_kernel_size = 2,
  });
  ASSERT_OK_AND_ASSIGN(InputImage expected_image,
                       image_preprocessor_->Preprocess(
                           InputImage(ReadFile(image_path)), img_params));

  EXPECT_THAT(input_data, ElementsAre(HasInputText(&expected_text1),
                                      HasInputImage(&expected_image)));
}

TEST_F(MultimodalProcessorHelperTest, ProcessImageVisualTokenBudget) {
  std::string image_path = GetImageTestdataPath("apple.bmp");
  const std::string prompt = "Here is <img>";
  const json messages =
      json::array({{{"role", "user"},
                    {"content",
                     {{{"type", "text"}, {"text", "Here is "}},
                      {{"type", "image"}, {"path", image_path}}}}}});

  MultimodalPromptProcessingConfig config = {
      .delimiter_regex = "(<img>)",
      .image_token_regex = "<img>",
  };
  ImagePreprocessParameter image_params;
  image_params.SetPatchifyConfig(ImagePreprocessParameter::PatchifyConfig{
      .patch_width = 16,
      .patch_height = 16,
      .max_num_patches = 100,
      .pooling_kernel_size = 3,
  });
  std::optional<int> visual_token_budget = 4;

  ASSERT_OK_AND_ASSIGN(
      const std::vector<InputData> input_data,
      ProcessMultimodalPrompt(prompt, messages, image_preprocessor_.get(),
                              audio_preprocessor_.get(), config, image_params,
                              visual_token_budget, /*dry_run=*/false,
                              FilePathAccess::kAllowed));

  InputText expected_text1("Here is ");
  ImagePreprocessParameter img_params;
  img_params.SetPatchifyConfig(ImagePreprocessParameter::PatchifyConfig{
      .patch_width = 16,
      .patch_height = 16,
      .max_num_patches = 36,  // budget * 9 = 4 * 9 = 36
      .pooling_kernel_size = 2,
  });
  ASSERT_OK_AND_ASSIGN(InputImage expected_image,
                       image_preprocessor_->Preprocess(
                           InputImage(ReadFile(image_path)), img_params));

  EXPECT_THAT(input_data, ElementsAre(HasInputText(&expected_text1),
                                      HasInputImage(&expected_image)));
}

TEST_F(MultimodalProcessorHelperTest, ProcessImageVisualTokenBudgetInvalid) {
  std::string image_path = GetImageTestdataPath("apple.bmp");
  const std::string prompt = "Here is <img>";
  const json messages =
      json::array({{{"role", "user"},
                    {"content",
                     {{{"type", "text"}, {"text", "Here is "}},
                      {{"type", "image"}, {"path", image_path}}}}}});

  MultimodalPromptProcessingConfig config = {
      .delimiter_regex = "(<img>)",
      .image_token_regex = "<img>",
  };
  ImagePreprocessParameter image_params;
  image_params.SetPatchifyConfig(ImagePreprocessParameter::PatchifyConfig{
      .patch_width = 16,
      .patch_height = 16,
      .max_num_patches = 100,
      .pooling_kernel_size = 2,
  });
  std::optional<int> visual_token_budget = 0;

  EXPECT_THAT(
      ProcessMultimodalPrompt(prompt, messages, image_preprocessor_.get(),
                              audio_preprocessor_.get(), config, image_params,
                              visual_token_budget, /*dry_run=*/false,
                              FilePathAccess::kAllowed),
      testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(MultimodalProcessorHelperTest,
       ProcessImageVisualTokenBudgetOverflowRejected) {
  std::string image_path = GetImageTestdataPath("apple.bmp");
  const std::string prompt = "Here is <img>";
  const json messages =
      json::array({{{"role", "user"},
                    {"content",
                     {{{"type", "text"}, {"text", "Here is "}},
                      {{"type", "image"}, {"path", image_path}}}}}});

  MultimodalPromptProcessingConfig config = {
      .delimiter_regex = "(<img>)",
      .image_token_regex = "<img>",
  };
  ImagePreprocessParameter image_params;
  image_params.SetPatchifyConfig(ImagePreprocessParameter::PatchifyConfig{
      .patch_width = 20,
      .patch_height = 20,
      .max_num_patches = 2304,
      .pooling_kernel_size = 2,
  });

  // Overflows signed 32-bit `budget * pooling^2` and `patches * patch_area *
  // 3`.
  for (int overflowing_budget : {1400000, 600000000}) {
    EXPECT_THAT(
        ProcessMultimodalPrompt(prompt, messages, image_preprocessor_.get(),
                                audio_preprocessor_.get(), config, image_params,
                                overflowing_budget),
        testing::status::StatusIs(absl::StatusCode::kInvalidArgument))
        << "budget=" << overflowing_budget;
  }
}

TEST_F(MultimodalProcessorHelperTest, MissingPreprocessorForImage) {
  std::string image_path = GetImageTestdataPath("apple.bmp");
  const std::string prompt = "Here is <img>";
  const json messages =
      json::array({{{"role", "user"},
                    {"content",
                     {{{"type", "text"}, {"text", "Here is "}},
                      {{"type", "image"}, {"path", image_path}}}}}});

  MultimodalPromptProcessingConfig config = {
      .delimiter_regex = "(<img>)",
      .image_token_regex = "<img>",
  };
  ImagePreprocessParameter image_params;

  EXPECT_THAT(
      ProcessMultimodalPrompt(prompt, messages, /*image_preprocessor=*/nullptr,
                              audio_preprocessor_.get(), config, image_params,
                              /*visual_token_budget=*/std::nullopt,
                              /*dry_run=*/false, FilePathAccess::kAllowed),
      testing::status::StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST_F(MultimodalProcessorHelperTest, MissingPreprocessorForAudio) {
  std::string audio_path = GetImageTestdataPath("audio_sample.wav");
  const std::string prompt = "Here is <audio>";
  const json messages =
      json::array({{{"role", "user"},
                    {"content",
                     {{{"type", "text"}, {"text", "Here is "}},
                      {{"type", "audio"}, {"path", audio_path}}}}}});

  MultimodalPromptProcessingConfig config = {
      .delimiter_regex = "(<audio>)",
      .audio_token_regex = "<audio>",
  };
  ImagePreprocessParameter image_params;

  EXPECT_THAT(ProcessMultimodalPrompt(
                  prompt, messages, image_preprocessor_.get(),
                  /*audio_preprocessor=*/nullptr, config, image_params,
                  /*visual_token_budget=*/std::nullopt, /*dry_run=*/false,
                  FilePathAccess::kAllowed),
              testing::status::StatusIs(absl::StatusCode::kFailedPrecondition));
}

TEST_F(MultimodalProcessorHelperTest, MismatchImageCountLess) {
  const std::string prompt = "Here is <img>";
  const json messages = json::array(
      {{{"role", "user"},
        {"content", {{{"type", "text"}, {"text", "Here is no image"}}}}}});

  MultimodalPromptProcessingConfig config = {
      .delimiter_regex = "(<img>)",
      .image_token_regex = "<img>",
  };
  ImagePreprocessParameter image_params;

  EXPECT_THAT(
      ProcessMultimodalPrompt(prompt, messages, image_preprocessor_.get(),
                              audio_preprocessor_.get(), config, image_params,
                              /*visual_token_budget=*/std::nullopt,
                              /*dry_run=*/false, FilePathAccess::kAllowed),
      testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(MultimodalProcessorHelperTest, MismatchImageCountMore) {
  std::string image_path = GetImageTestdataPath("apple.bmp");
  const std::string prompt = "Here is text only";
  const json messages =
      json::array({{{"role", "user"},
                    {"content",
                     {{{"type", "text"}, {"text", "Here is "}},
                      {{"type", "image"}, {"path", image_path}}}}}});

  MultimodalPromptProcessingConfig config = {
      .delimiter_regex = "(<img>)",
      .image_token_regex = "<img>",
  };
  ImagePreprocessParameter image_params;

  EXPECT_THAT(
      ProcessMultimodalPrompt(prompt, messages, image_preprocessor_.get(),
                              audio_preprocessor_.get(), config, image_params,
                              /*visual_token_budget=*/std::nullopt,
                              /*dry_run=*/false, FilePathAccess::kAllowed),
      testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(MultimodalProcessorHelperTest, MismatchAudioCountLess) {
  const std::string prompt = "Here is <audio>";
  const json messages = json::array(
      {{{"role", "user"},
        {"content", {{{"type", "text"}, {"text", "Here is no audio"}}}}}});

  MultimodalPromptProcessingConfig config = {
      .delimiter_regex = "(<audio>)",
      .audio_token_regex = "<audio>",
  };
  ImagePreprocessParameter image_params;

  EXPECT_THAT(
      ProcessMultimodalPrompt(prompt, messages, image_preprocessor_.get(),
                              audio_preprocessor_.get(), config, image_params,
                              /*visual_token_budget=*/std::nullopt,
                              /*dry_run=*/false, FilePathAccess::kAllowed),
      testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(MultimodalProcessorHelperTest, MismatchAudioCountMore) {
  std::string audio_path = GetImageTestdataPath("audio_sample.wav");
  const std::string prompt = "Here is text only";
  const json messages =
      json::array({{{"role", "user"},
                    {"content",
                     {{{"type", "text"}, {"text", "Here is "}},
                      {{"type", "audio"}, {"path", audio_path}}}}}});

  MultimodalPromptProcessingConfig config = {
      .delimiter_regex = "(<audio>)",
      .audio_token_regex = "<audio>",
  };
  ImagePreprocessParameter image_params;

  EXPECT_THAT(
      ProcessMultimodalPrompt(prompt, messages, image_preprocessor_.get(),
                              audio_preprocessor_.get(), config, image_params,
                              /*visual_token_budget=*/std::nullopt,
                              /*dry_run=*/false, FilePathAccess::kAllowed),
      testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
}

// Returns the dimensions of `tensor`.
std::vector<int> GetTensorDimensions(const ::litert::TensorBuffer& tensor) {
  auto tensor_type = tensor.TensorType();
  EXPECT_TRUE(tensor_type.HasValue());
  const auto& dimensions = tensor_type.Value().Layout().Dimensions();
  return std::vector<int>(dimensions.begin(), dimensions.end());
}

TEST_F(MultimodalProcessorHelperTest, DryRunPatchifiedImageMatchesFull) {
  std::string image_path = GetImageTestdataPath("apple.bmp");
  const std::string prompt = "Here is <img>";
  const json messages =
      json::array({{{"role", "user"},
                    {"content",
                     {{{"type", "text"}, {"text", "Here is "}},
                      {{"type", "image"}, {"path", image_path}}}}}});
  MultimodalPromptProcessingConfig config = {
      .delimiter_regex = "(<img>)",
      .image_token_regex = "<img>",
      .add_image_end = true,
  };
  ImagePreprocessParameter image_params;
  image_params.SetPatchifyConfig(ImagePreprocessParameter::PatchifyConfig{
      .patch_width = 16,
      .patch_height = 16,
      .max_num_patches = 2520,
      .pooling_kernel_size = 3,
  });

  ASSERT_OK_AND_ASSIGN(
      const std::vector<InputData> full,
      ProcessMultimodalPrompt(prompt, messages, image_preprocessor_.get(),
                              audio_preprocessor_.get(), config, image_params,
                              /*visual_token_budget=*/std::nullopt,
                              /*dry_run=*/false, FilePathAccess::kAllowed));
  ASSERT_OK_AND_ASSIGN(
      const std::vector<InputData> dry_run,
      ProcessMultimodalPrompt(prompt, messages, image_preprocessor_.get(),
                              audio_preprocessor_.get(), config, image_params,
                              /*visual_token_budget=*/std::nullopt,
                              /*dry_run=*/true, FilePathAccess::kAllowed));

  InputText expected_text("Here is ");
  EXPECT_THAT(dry_run, ElementsAre(HasInputText(&expected_text), testing::_,
                                   HasInputImageEnd()));
  ASSERT_EQ(full.size(), dry_run.size());
  ASSERT_OK_AND_ASSIGN(
      const auto* full_map,
      std::get<InputImage>(full[1]).GetPreprocessedImageTensorMap());
  ASSERT_OK_AND_ASSIGN(
      const auto* dry_run_map,
      std::get<InputImage>(dry_run[1]).GetPreprocessedImageTensorMap());
  // Only the patch positions are computed, with the same patch grid.
  EXPECT_FALSE(dry_run_map->contains("images"));
  EXPECT_EQ(GetTensorDimensions(dry_run_map->at("positions_xy")),
            GetTensorDimensions(full_map->at("positions_xy")));
}

TEST_F(MultimodalProcessorHelperTest, DryRunFixedSizeImageIsNotDecoded) {
  std::string image_path = GetImageTestdataPath("apple.bmp");
  const std::string prompt = "<img>";
  const json messages =
      json::array({{{"role", "user"},
                    {"content", {{{"type", "image"}, {"path", image_path}}}}}});
  MultimodalPromptProcessingConfig config = {
      .delimiter_regex = "(<img>)",
      .image_token_regex = "<img>",
  };
  ImagePreprocessParameter image_params;
  image_params.SetTargetDimensions(Dimensions({1, 224, 128, 3}));

  ASSERT_OK_AND_ASSIGN(
      const std::vector<InputData> dry_run,
      ProcessMultimodalPrompt(prompt, messages, image_preprocessor_.get(),
                              audio_preprocessor_.get(), config, image_params,
                              /*visual_token_budget=*/std::nullopt,
                              /*dry_run=*/true, FilePathAccess::kAllowed));

  // A fixed-size image always consumes the same number of tokens, so it is
  // passed through undecoded.
  ASSERT_EQ(dry_run.size(), 1);
  const InputImage& image = std::get<InputImage>(dry_run[0]);
  EXPECT_FALSE(image.IsTensorBuffer());
  EXPECT_FALSE(image.IsTensorBufferMap());
}

TEST_F(MultimodalProcessorHelperTest, DryRunAudioMatchesFull) {
  std::string audio_path = GetImageTestdataPath("audio_sample.wav");
  const std::string prompt = "<audio>";
  const json messages =
      json::array({{{"role", "user"},
                    {"content", {{{"type", "audio"}, {"path", audio_path}}}}}});
  MultimodalPromptProcessingConfig config = {
      .delimiter_regex = "(<audio>)",
      .audio_token_regex = "<audio>",
      .add_audio_end = true,
  };
  ImagePreprocessParameter image_params;

  ASSERT_OK_AND_ASSIGN(
      const std::vector<InputData> full,
      ProcessMultimodalPrompt(prompt, messages, image_preprocessor_.get(),
                              audio_preprocessor_.get(), config, image_params,
                              /*visual_token_budget=*/std::nullopt,
                              /*dry_run=*/false, FilePathAccess::kAllowed));
  ASSERT_OK_AND_ASSIGN(
      const std::vector<InputData> dry_run,
      ProcessMultimodalPrompt(prompt, messages, image_preprocessor_.get(),
                              audio_preprocessor_.get(), config, image_params,
                              /*visual_token_budget=*/std::nullopt,
                              /*dry_run=*/true, FilePathAccess::kAllowed));

  EXPECT_THAT(dry_run, ElementsAre(testing::_, HasInputAudioEnd()));
  ASSERT_OK_AND_ASSIGN(
      const ::litert::TensorBuffer* full_audio,
      std::get<InputAudio>(full[0]).GetPreprocessedAudioTensor());
  ASSERT_OK_AND_ASSIGN(
      const ::litert::TensorBuffer* dry_run_audio,
      std::get<InputAudio>(dry_run[0]).GetPreprocessedAudioTensor());
  EXPECT_EQ(GetTensorDimensions(*dry_run_audio),
            GetTensorDimensions(*full_audio));
}

// Wrapper around AudioPreprocessor that leaves GetPreprocessedAudioDimensions()
// unimplemented to exercise the fallback to full preprocessing.
class AudioPreprocessorWithoutDimensions : public AudioPreprocessor {
 public:
  explicit AudioPreprocessorWithoutDimensions(AudioPreprocessor& inner)
      : inner_(inner) {}
  absl::StatusOr<InputAudio> Preprocess(
      const InputAudio& input_audio) override {
    return inner_.Preprocess(input_audio);
  }
  void Reset() override { inner_.Reset(); }

 private:
  AudioPreprocessor& inner_;
};

TEST_F(MultimodalProcessorHelperTest, DryRunAudioFallsBackToFullPreprocessing) {
  AudioPreprocessorWithoutDimensions fallback_preprocessor(
      *audio_preprocessor_);
  std::string audio_path = GetImageTestdataPath("audio_sample.wav");
  const std::string prompt = "<audio>";
  const json messages =
      json::array({{{"role", "user"},
                    {"content", {{{"type", "audio"}, {"path", audio_path}}}}}});
  MultimodalPromptProcessingConfig config = {
      .delimiter_regex = "(<audio>)",
      .audio_token_regex = "<audio>",
      .add_audio_end = true,
  };
  ImagePreprocessParameter image_params;

  ASSERT_OK_AND_ASSIGN(
      const std::vector<InputData> dry_run,
      ProcessMultimodalPrompt(prompt, messages, image_preprocessor_.get(),
                              &fallback_preprocessor, config, image_params,
                              /*visual_token_budget=*/std::nullopt,
                              /*dry_run=*/true, FilePathAccess::kAllowed));

  ASSERT_OK_AND_ASSIGN(
      InputAudio expected_audio,
      audio_preprocessor_->Preprocess(InputAudio(ReadFile(audio_path))));
  EXPECT_THAT(dry_run,
              ElementsAre(HasInputAudio(&expected_audio), HasInputAudioEnd()));
}

// Returns a raw RGB888 video frame item of `width` x `height`.
json RawFrame(int width, int height) {
  return {{"pixels", absl::Base64Escape(std::string(width * height * 3, 7))},
          {"width", width},
          {"height", height}};
}

ImagePreprocessParameter PatchifyParams() {
  ImagePreprocessParameter params;
  params.SetPatchifyConfig(ImagePreprocessParameter::PatchifyConfig{
      .patch_width = 16,
      .patch_height = 16,
      .max_num_patches = 64,
      .pooling_kernel_size = 2,
      .emit_positions = true,
      .merge_patches = true,
  });
  return params;
}

TEST_F(MultimodalProcessorHelperTest, LoadVideoFramesTimestamps) {
  const std::string image_path = GetImageTestdataPath("apple.bmp");
  const json video = {
      {"type", "video"},
      {"fps", 4.0},
      {"frames", json::array({{{"path", image_path}},
                              RawFrame(32, 16),
                              {{"path", image_path}, {"timestamp", 3.5}}})},
  };

  ASSERT_OK_AND_ASSIGN(std::vector<VideoFrame> frames,
                       LoadVideoFrames(video, /*default_fps=*/2.0));

  ASSERT_EQ(frames.size(), 3);
  EXPECT_FALSE(frames[0].is_raw);
  EXPECT_EQ(frames[0].item, &video["frames"][0]);
  EXPECT_TRUE(frames[1].is_raw);
  EXPECT_EQ(frames[1].width, 32);
  EXPECT_EQ(frames[1].height, 16);
  // `index / fps` without a timestamp (item fps 4 overrides the default 2).
  EXPECT_DOUBLE_EQ(frames[0].timestamp, 0.0);
  EXPECT_DOUBLE_EQ(frames[1].timestamp, 0.25);
  EXPECT_DOUBLE_EQ(frames[2].timestamp, 3.5);
}

TEST_F(MultimodalProcessorHelperTest, LoadVideoFramesRejectsMalformedItems) {
  for (const json& video : {
           json{{"type", "video"}},
           json{{"type", "video"}, {"frames", json::array()}},
           json{{"type", "video"},
                {"fps", 0},
                {"frames", json::array({RawFrame(2, 2)})}},
           json{{"type", "video"},
                {"frames", json::array({{{"pixels", "AAAA"}}})}},
           json{{"type", "video"}, {"frames", json::array({{{"x", 1}}})}},
           json{{"type", "video"},
                {"frames",
                 json::array(
                     {{{"pixels", "AAAA"}, {"width", -2}, {"height", 2}}})}},
           json{{"type", "video"},
                {"frames", json::array({{{"pixels", "AAAA"},
                                         {"width", 100000},
                                         {"height", 100000}}})}},
           json{{"type", "video"},
                {"frames",
                 json::array({{{"pixels", 3}, {"width", 1}, {"height", 1}}})}},
       }) {
    EXPECT_THAT(LoadVideoFrames(video, 2.0),
                testing::status::StatusIs(absl::StatusCode::kInvalidArgument))
        << video.dump();
  }
}

TEST_F(MultimodalProcessorHelperTest, PreprocessVideoFramesChecksSizes) {
  const json video = {
      {"frames", json::array({RawFrame(64, 32), RawFrame(64, 32)})}};
  ASSERT_OK_AND_ASSIGN(std::vector<VideoFrame> frames,
                       LoadVideoFrames(video, 2.0));
  ASSERT_OK_AND_ASSIGN(
      std::vector<InputImage> images,
      PreprocessVideoFrames(*image_preprocessor_, frames, PatchifyParams(),
                            FilePathAccess::kDisabled));
  EXPECT_EQ(images.size(), 2);

  const json mixed_video = {
      {"frames", json::array({RawFrame(64, 32), RawFrame(64, 64)})}};
  ASSERT_OK_AND_ASSIGN(std::vector<VideoFrame> mixed,
                       LoadVideoFrames(mixed_video, 2.0));
  EXPECT_THAT(
      PreprocessVideoFrames(*image_preprocessor_, mixed, PatchifyParams(),
                            FilePathAccess::kDisabled),
      testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(MultimodalProcessorHelperTest, PreprocessVideoFramesRejectsBadPixels) {
  ImagePreprocessParameter dry_run_params = PatchifyParams();
  dry_run_params.SetDryRun(true);
  for (const json& frame : {
           json{{"pixels", "not base64!"}, {"width", 2}, {"height", 2}},
           // 2x2 RGB needs 12 bytes, not 3.
           json{{"pixels", "AAAA"}, {"width", 2}, {"height", 2}},
           // Binary payload with wrong byte count (3 instead of 12).
           json{{"pixels", json::binary({1, 2, 3})},
                {"width", 2},
                {"height", 2}},
       }) {
    const json video = {{"frames", json::array({frame})}};
    ASSERT_OK_AND_ASSIGN(std::vector<VideoFrame> frames,
                         LoadVideoFrames(video, 2.0));
    EXPECT_THAT(
        PreprocessVideoFrames(*image_preprocessor_, frames, PatchifyParams(),
                              FilePathAccess::kDisabled),
        testing::status::StatusIs(absl::StatusCode::kInvalidArgument))
        << frame.dump();
    EXPECT_THAT(
        PreprocessVideoFrames(*image_preprocessor_, frames, dry_run_params,
                              FilePathAccess::kDisabled),
        testing::status::StatusIs(absl::StatusCode::kInvalidArgument))
        << frame.dump();
  }
}

TEST_F(MultimodalProcessorHelperTest, TemporalPairAndRepeatedFrame) {
  const json video = {
      {"frames", json::array({RawFrame(64, 32), RawFrame(64, 32)})}};
  ASSERT_OK_AND_ASSIGN(std::vector<VideoFrame> frames,
                       LoadVideoFrames(video, 2.0));
  ASSERT_OK_AND_ASSIGN(
      std::vector<InputImage> images,
      PreprocessVideoFrames(*image_preprocessor_, frames, PatchifyParams(),
                            FilePathAccess::kDisabled));

  ASSERT_OK_AND_ASSIGN(InputImage pair,
                       CreateTemporalPairImage(images[0], images[1]));
  ASSERT_OK_AND_ASSIGN(const auto* pair_tensors,
                       pair.GetPreprocessedImageTensorMap());
  EXPECT_TRUE(pair_tensors->contains("images"));
  EXPECT_TRUE(pair_tensors->contains("images_t1"));
  EXPECT_TRUE(pair_tensors->contains("positions_xy"));

  std::vector<InputData> input_data;
  input_data.emplace_back(InputText("text"));
  input_data.emplace_back(std::move(images[0]));
  ASSERT_OK(AddRepeatedTemporalFrame(input_data));
  ASSERT_OK_AND_ASSIGN(
      const auto* still_tensors,
      std::get<InputImage>(input_data[1]).GetPreprocessedImageTensorMap());
  EXPECT_TRUE(still_tensors->contains("images_t1"));
}

TEST_F(MultimodalProcessorHelperTest, RejectsPathWhenAllowFilePathsFalse) {
  std::string image_path = GetImageTestdataPath("apple.bmp");
  std::string audio_path = GetImageTestdataPath("audio_sample.wav");

  const json image_messages =
      json::array({{{"role", "user"},
                    {"content",
                     {{{"type", "text"}, {"text", "Show: "}},
                      {{"type", "image"}, {"path", image_path}}}}}});
  MultimodalPromptProcessingConfig image_config = {
      .delimiter_regex = "(<img>)",
      .image_token_regex = "<img>",
      .boi_token = "<boi>",
  };
  ImagePreprocessParameter image_params;
  image_params.SetTargetDimensions(Dimensions({1, 224, 128, 3}));
  EXPECT_THAT(ProcessMultimodalPrompt("Show: <img>", image_messages,
                                      image_preprocessor_.get(),
                                      audio_preprocessor_.get(), image_config,
                                      MultimodalPromptProcessingOptions{
                                          .image_params = image_params,
                                          .file_path_access =
                                              FilePathAccess::kDisabled,
                                      }),
              testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
  // Defaults to FilePathAccess::kDisabled when omitted.
  EXPECT_THAT(ProcessMultimodalPrompt("Show: <img>", image_messages,
                                      image_preprocessor_.get(),
                                      audio_preprocessor_.get(), image_config,
                                      MultimodalPromptProcessingOptions{
                                          .image_params = image_params,
                                      }),
              testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(ProcessMultimodalPrompt("Show: <img>", image_messages,
                                      image_preprocessor_.get(),
                                      audio_preprocessor_.get(), image_config,
                                      image_params),
              testing::status::StatusIs(absl::StatusCode::kInvalidArgument));

  const json audio_messages =
      json::array({{{"role", "user"},
                    {"content",
                     {{{"type", "text"}, {"text", "Listen: "}},
                      {{"type", "audio"}, {"path", audio_path}}}}}});
  MultimodalPromptProcessingConfig audio_config = {
      .delimiter_regex = "(<audio>)",
      .audio_token_regex = "<audio>",
      .boa_token = "<boa>",
  };
  EXPECT_THAT(ProcessMultimodalPrompt("Listen: <audio>", audio_messages,
                                      /*image_preprocessor=*/nullptr,
                                      audio_preprocessor_.get(), audio_config,
                                      MultimodalPromptProcessingOptions{
                                          .file_path_access =
                                              FilePathAccess::kDisabled,
                                      }),
              testing::status::StatusIs(absl::StatusCode::kInvalidArgument));

  const json video = {{"frames", json::array({{{"path", image_path}}})}};
  ASSERT_OK_AND_ASSIGN(std::vector<VideoFrame> frames,
                       LoadVideoFrames(video, 2.0));
  EXPECT_THAT(
      PreprocessVideoFrames(*image_preprocessor_, frames, PatchifyParams(),
                            FilePathAccess::kDisabled),
      testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::lm
