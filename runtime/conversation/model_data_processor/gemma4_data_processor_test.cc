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

#include "runtime/conversation/model_data_processor/gemma4_data_processor.h"

#include <filesystem>  // NOLINT: Required for path manipulation.
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "runtime/components/constrained_decoding/tool_choice.h"
#include "runtime/components/prompt_template.h"
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/gemma3_data_processor_config.h"
#include "runtime/conversation/model_data_processor/gemma4_data_processor_config.h"
#include "runtime/conversation/model_data_processor/model_data_processor.h"
#include "runtime/conversation/model_data_processor/test_utils.h"
#include "runtime/conversation/prompt_utils.h"
#include "runtime/engine/io_types.h"
#include "runtime/util/test_utils.h"  // NOLINT
#include "support/tokenizer/tokenizer.h"

#if !defined(LITERT_LM_USE_FST_TOOL_CALL_CONSTRAINTS)
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "runtime/components/constrained_decoding/bitmap.h"
#include "runtime/components/constrained_decoding/constraint.h"
#endif  // !LITERT_LM_USE_FST_TOOL_CALL_CONSTRAINTS

namespace litert::lm {
namespace {

using json = nlohmann::ordered_json;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::status::IsOkAndHolds;

// Checks that the image tensor map has the expected keys and that the image
// tensor has at most `max_num_patches` patches.
MATCHER_P(HasInputImage, max_num_patches, "") {
  if (!std::holds_alternative<InputImage>(arg)) {
    return false;
  }
  if (!std::get<InputImage>(arg).IsTensorBufferMap()) {
    return false;
  }
  auto tensor_map = std::get<InputImage>(arg).GetPreprocessedImageTensorMap();
  if (!tensor_map.ok()) {
    return false;
  }
  if (!(*tensor_map)->contains("images")) {
    return false;
  }
  if (!(*tensor_map)->contains("positions_xy")) {
    return false;
  }
  auto image_tensor = (*tensor_map)->at("images").Duplicate();
  auto image_tensor_type = (*image_tensor).TensorType();
  if ((*image_tensor_type).Layout().Dimensions()[1] > max_num_patches) {
    return false;
  }
  return true;
}

class FakeNonSentencePieceTokenizer : public ::litert::support::Tokenizer {
 public:
  ::litert::support::TokenizerType GetTokenizerType() const override {
    return ::litert::support::TokenizerType::kHuggingFace;
  }
  absl::StatusOr<std::vector<int>> TextToTokenIds(
      absl::string_view text) const override {
    return std::vector<int>{};
  }
  absl::StatusOr<int> TokenToId(absl::string_view token) override { return 0; }
  absl::StatusOr<std::string> TokenIdsToText(
      absl::Span<const int> token_ids, bool skip_special_tokens) override {
    return "";
  }
  std::vector<std::string> GetTokens() const override { return {}; }
  int GetVocabSize() const override { return 0; }
};

class Gemma4DataProcessorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto tokenizer = SentencePieceTokenizer::CreateFromFile(
        GetTestdataPath("gemma4_sentencepiece.model"));
    ASSERT_OK(tokenizer);
    tokenizer_ = std::move(*tokenizer);
  }

  std::unique_ptr<Tokenizer> tokenizer_;
};

class Gemma4DataProcessorImageTest
    : public Gemma4DataProcessorTest,
      public ::testing::WithParamInterface<std::string> {};

TEST_F(Gemma4DataProcessorTest, ToInputDataVectorTextOnly) {
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create());
  const std::string rendered_template_prompt =
      "<|turn>user\ntest prompt\n<turn|>";
  const nlohmann::ordered_json messages = {
      {"role", "user"},
      {"content", "test prompt"},
  };
  ASSERT_OK_AND_ASSIGN(
      const std::vector<InputData> input_data,
      processor->ToInputDataVector(rendered_template_prompt, messages, {}));

  InputText expected_text("<|turn>user\ntest prompt\n<turn|>");
  EXPECT_THAT(input_data, ElementsAre(HasInputText(&expected_text)));
}

TEST_P(Gemma4DataProcessorImageTest, ToInputDataVectorTextAndImage) {
  std::string image_name = GetParam();
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create(
                                           /*Gemma4DataProcessorConfig=*/
                                           {.max_num_patches = 2520}));
  const std::string rendered_template_prompt =
      "<|turn>user\nHere is an image of apples <|image|><turn|>";

  std::string image_path = GetImageTestdataPath(image_name);
  const nlohmann::ordered_json message = {
      {"role", "user"},
      {"content",
       {{{"type", "text"}, {"text", "Here is an image of apples "}},
        {{"type", "image"}, {"path", image_path}}}}};

  {
    ASSERT_OK_AND_ASSIGN(
        const std::vector<InputData> input_data,
        processor->ToInputDataVector(rendered_template_prompt,
                                     json::array({message}), {}));

    InputText expected_text1(
        "<|turn>user\nHere is an image of apples <|image>");
    InputText expected_text2("<turn|>");
    EXPECT_THAT(input_data,
                ElementsAre(HasInputText(&expected_text1), HasInputImage(2520),
                            HasInputImageEnd(), HasInputText(&expected_text2)));
  }

  {
    // Override the visual token budget to 100 at runtime.
    ASSERT_OK_AND_ASSIGN(
        const std::vector<InputData> input_data,
        processor->ToInputDataVector(
            rendered_template_prompt, json::array({message}),
            Gemma4DataProcessorArguments{.visual_token_budget = 100}));

    InputText expected_text1(
        "<|turn>user\nHere is an image of apples <|image>");
    InputText expected_text2("<turn|>");
    EXPECT_THAT(input_data,
                ElementsAre(HasInputText(&expected_text1), HasInputImage(900),
                            HasInputImageEnd(), HasInputText(&expected_text2)));
  }

  {
    // Override the visual token budget to 300 at runtime, which is larger than
    // the max_num_patches / 9 in the config. The visual token budget should
    // overwrite max_num_patches.
    ASSERT_OK_AND_ASSIGN(
        const std::vector<InputData> input_data,
        processor->ToInputDataVector(
            rendered_template_prompt, json::array({message}),
            Gemma4DataProcessorArguments{.visual_token_budget = 300}));

    InputText expected_text1(
        "<|turn>user\nHere is an image of apples <|image>");
    InputText expected_text2("<turn|>");
    EXPECT_THAT(input_data,
                ElementsAre(HasInputText(&expected_text1), HasInputImage(2700),
                            HasInputImageEnd(), HasInputText(&expected_text2)));
  }
}

// Returns the dimensions of the "positions_xy" tensor of the image in
// `input_data`.
std::vector<int> GetImagePositionsDimensions(const InputData& input_data) {
  auto tensor_map =
      std::get<InputImage>(input_data).GetPreprocessedImageTensorMap();
  if (!tensor_map.ok()) {
    ADD_FAILURE() << tensor_map.status();
    return {};
  }
  auto tensor_type = (*tensor_map)->at("positions_xy").TensorType();
  if (!tensor_type.HasValue()) {
    ADD_FAILURE() << tensor_type.Error().Message();
    return {};
  }
  const auto& dimensions = tensor_type.Value().Layout().Dimensions();
  return std::vector<int>(dimensions.begin(), dimensions.end());
}

TEST_P(Gemma4DataProcessorImageTest, DryRunMatchesPatchGrid) {
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create(
                                           /*Gemma4DataProcessorConfig=*/
                                           {.max_num_patches = 2520}));
  const std::string rendered_template_prompt =
      "<|turn>user\nHere is an image of apples <|image|><turn|>";
  const nlohmann::ordered_json messages = json::array(
      {{{"role", "user"},
        {"content",
         {{{"type", "text"}, {"text", "Here is an image of apples "}},
          {{"type", "image"}, {"path", GetImageTestdataPath(GetParam())}}}}}});

  for (const Gemma4DataProcessorArguments& args :
       {Gemma4DataProcessorArguments{},
        Gemma4DataProcessorArguments{.visual_token_budget = 100}}) {
    ASSERT_OK_AND_ASSIGN(
        const std::vector<InputData> full,
        processor->ToInputDataVector(rendered_template_prompt, messages, args));
    ASSERT_OK_AND_ASSIGN(const DataProcessorArguments dry_run_args,
                         processor->WithDryRun(args));
    ASSERT_OK_AND_ASSIGN(const std::vector<InputData> dry_run,
                         processor->ToInputDataVector(rendered_template_prompt,
                                                      messages, dry_run_args));

    InputText expected_text1(
        "<|turn>user\nHere is an image of apples <|image>");
    InputText expected_text2("<turn|>");
    EXPECT_THAT(dry_run,
                ElementsAre(HasInputText(&expected_text1), testing::_,
                            HasInputImageEnd(), HasInputText(&expected_text2)));
    ASSERT_EQ(full.size(), dry_run.size());
    // Only the patch positions are computed in a dry run, with the same patch
    // grid.
    ASSERT_OK_AND_ASSIGN(
        const auto* dry_run_map,
        std::get<InputImage>(dry_run[1]).GetPreprocessedImageTensorMap());
    EXPECT_FALSE(dry_run_map->contains("images"));
    EXPECT_EQ(GetImagePositionsDimensions(dry_run[1]),
              GetImagePositionsDimensions(full[1]));
  }
}

TEST_F(Gemma4DataProcessorTest, WithDryRun) {
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create());

  // Empty arguments are treated as default Gemma4DataProcessorArguments.
  ASSERT_OK_AND_ASSIGN(DataProcessorArguments args,
                       processor->WithDryRun(std::monostate{}));
  ASSERT_TRUE(std::holds_alternative<Gemma4DataProcessorArguments>(args));
  EXPECT_TRUE(std::get<Gemma4DataProcessorArguments>(args).dry_run);
  EXPECT_EQ(std::get<Gemma4DataProcessorArguments>(args).visual_token_budget,
            std::nullopt);

  // Other arguments are preserved.
  ASSERT_OK_AND_ASSIGN(args, processor->WithDryRun(Gemma4DataProcessorArguments{
                                 .visual_token_budget = 100}));
  ASSERT_TRUE(std::holds_alternative<Gemma4DataProcessorArguments>(args));
  EXPECT_TRUE(std::get<Gemma4DataProcessorArguments>(args).dry_run);
  EXPECT_EQ(std::get<Gemma4DataProcessorArguments>(args).visual_token_budget,
            100);

  // Arguments of another model are rejected, as in ToInputDataVector().
  EXPECT_THAT(processor->WithDryRun(Gemma3DataProcessorArguments{}),
              testing::status::StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST_F(Gemma4DataProcessorTest, ToMessage) {
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create());

  ASSERT_OK_AND_ASSIGN(
      const Message message,
      processor->ToMessage(Responses(TaskState::kProcessing, {"test response"}),
                           std::monostate{}));

  EXPECT_EQ(
      message,
      json({{"role", "assistant"},
            {"content", {{{"type", "text"}, {"text", "test response"}}}}}));
}

TEST_F(Gemma4DataProcessorTest, ToMessageWithToolCalls) {
  Gemma4DataProcessorConfig config;
  JsonPreface preface{.tools = nlohmann::ordered_json::parse(
                          R"json([{
                            "name": "tool_name",
                            "parameters": {
                              "type": "object",
                              "properties": {
                                "x": {
                                  "type": "integer"
                                }
                              }
                            }
                          }])json")};

  ASSERT_OK_AND_ASSIGN(auto processor,
                       Gemma4DataProcessor::Create(config, preface));

  ASSERT_OK_AND_ASSIGN(
      const Message message,
      processor->ToMessage(
          Responses(TaskState::kProcessing,
                    {"This is some text.\n"
                     "<|tool_call>call:tool_name{x:1}<tool_call|>"
                     "<|tool_call>call:tool_name{x:2}<tool_call|>"}),
          std::monostate{}));

  EXPECT_EQ(message, nlohmann::ordered_json::parse(R"json({
    "role": "assistant",
    "content": [
      {
        "type": "text",
        "text": "This is some text.\n"
      }
    ],
    "tool_calls": [
      {
        "type": "function",
        "function": {
          "name": "tool_name",
          "arguments": {
            "x": 1
          }
        }
      },
      {
        "type": "function",
        "function": {
          "name": "tool_name",
          "arguments": {
            "x": 2
          }
        }
      }
    ]
  })json"));
}

TEST_F(Gemma4DataProcessorTest, PromptTemplateToInputDataVectorTextOnly) {
  const std::string test_file_path =
      GetModelPath("gemma4/chat_template_e2b_e4b.jinja");
  ASSERT_OK_AND_ASSIGN(const std::string template_content,
                       GetContents(test_file_path));
  PromptTemplate prompt_template(template_content);

  const nlohmann::ordered_json messages = {
      {{"role", "system"},
       {"content", nlohmann::ordered_json::array(
                       {{{"type", "text"}, {"text", "Hello world!"}}})}},
      {{"role", "user"},
       {"content", nlohmann::ordered_json::array(
                       {{{"type", "text"}, {"text", "How are you?"}}})}},
      {{"role", "assistant"},
       {"content", nlohmann::ordered_json::array(
                       {{{"type", "text"},
                         {"text", "I am doing well, thanks for asking."}}})}},
      {{"role", "user"},
       {"content",
        nlohmann::ordered_json::array(
            {{{"type", "text"}, {"text", "What is the capital of France?"}}})}},
  };
  PromptTemplateInput template_input = {.messages = messages,
                                        .add_generation_prompt = true};

  ASSERT_OK_AND_ASSIGN(const std::string rendered_prompt,
                       prompt_template.Apply(template_input));

  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create());
  ASSERT_OK_AND_ASSIGN(
      const std::vector<InputData> input_data,
      processor->ToInputDataVector(rendered_prompt, messages, {}));
  InputText expected_text(R"(<|turn>system
Hello world!<turn|>
<|turn>user
How are you?<turn|>
<|turn>model
I am doing well, thanks for asking.<turn|>
<|turn>user
What is the capital of France?<turn|>
<|turn>model
)");
  EXPECT_THAT(input_data, ElementsAre(HasInputText(&expected_text)));
}

TEST_F(Gemma4DataProcessorTest, FormatTools) {
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create());
  nlohmann::ordered_json tools = nlohmann::ordered_json::parse(R"json([
    {
      "name": "get_weather",
      "description": "Gets weather information.",
      "parameters": {
        "properties": {
          "location": {
            "type": "string",
            "description": "Weather location."
          }
        },
        "required": ["location"]
      }
    },
    {
      "name": "get_stock_price",
      "description": "Gets stock price.",
      "parameters": {
        "properties": {
          "symbol": {
            "type": "string",
            "description": "Stock symbol."
          }
        },
        "required": ["symbol"]
      }
    }
  ])json");

  // Tools should be passed through unchanged to the template.
  EXPECT_THAT(processor->FormatTools(tools), IsOkAndHolds(tools));
}

TEST_F(Gemma4DataProcessorTest, MessageToTemplateInputWithStringContent) {
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create());
  const nlohmann::ordered_json message = {
      {"role", "user"},
      {"content", "test prompt"},
  };

  EXPECT_THAT(processor->MessageToTemplateInput(message),
              IsOkAndHolds(nlohmann::ordered_json({
                  {"role", "user"},
                  {"content", {{{"type", "text"}, {"text", "test prompt"}}}},
              })));
}

TEST_F(Gemma4DataProcessorTest, MessageToTemplateInputWithTextContent) {
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create());
  const nlohmann::ordered_json message = {
      {"role", "user"},
      {"content", {{{"type", "text"}, {"text", "test prompt"}}}},
  };

  // Text content items should be unchanged.
  EXPECT_THAT(processor->MessageToTemplateInput(message),
              IsOkAndHolds(message));
}

TEST_F(Gemma4DataProcessorTest, MessageToTemplateInputNoContent) {
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create());
  const nlohmann::ordered_json message = {
      {"role", "user"},
  };

  // The template input should be the same as the original message if there is
  // no content or tool calls.
  EXPECT_THAT(processor->MessageToTemplateInput(message),
              IsOkAndHolds(message));
}

TEST_F(Gemma4DataProcessorTest, MessageToTemplateInputWithToolCalls) {
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create());
  const nlohmann::ordered_json message = nlohmann::ordered_json::parse(R"json({
    "role": "assistant",
    "content": [
      {
        "type": "text",
        "text": "This is some text."
      }
    ],
    "tool_calls": [
      {
        "type": "function",
        "function": {
          "name": "tool1",
          "arguments": {
            "x": 1
          }
        }
      },
      {
        "type": "function",
        "function": {
          "name": "tool2",
          "arguments": {
            "y": "foo"
          }
        }
      }
    ]
  })json");

  // Message with tool calls should be passed through unchanged to the template.
  EXPECT_THAT(processor->MessageToTemplateInput(message),
              IsOkAndHolds(message));
}

TEST_F(Gemma4DataProcessorTest, MessageToTemplateInputWithToolResponses) {
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create());
  const nlohmann::ordered_json message = nlohmann::ordered_json::parse(R"json({
    "role": "tool",
    "content": [
      {
        "type": "tool_response",
        "tool_response": {
          "name": "tool_1",
          "value": {
            "key1": "value1",
            "key2": "value2"
          }
        }
      },
      {
        "type": "tool_response",
        "tool_response": {
          "name": "tool_2",
          "value": {
            "key3": "value3",
            "key4": "value4"
          }
        }
      }
    ]
  })json");

  // Tool responses should be passed through unchanged to the template.
  EXPECT_THAT(processor->MessageToTemplateInput(message),
              IsOkAndHolds(message));
}

struct RenderTemplateTestCase {
  std::string jinja_template_file;
};

class Gemma4RenderTemplateTest
    : public Gemma4DataProcessorTest,
      public ::testing::WithParamInterface<RenderTemplateTestCase> {};

TEST_P(Gemma4RenderTemplateTest, RenderTemplateUserTurn) {
  const RenderTemplateTestCase& test_case = GetParam();

  // Load the prompt template.
  const std::string test_file_path =
      GetModelPath(test_case.jinja_template_file);
  ASSERT_OK_AND_ASSIGN(const std::string template_content,
                       GetContents(test_file_path));
  PromptTemplate prompt_template(template_content);

  // Create the message history.
  const nlohmann::ordered_json messages = nlohmann::ordered_json::parse(R"json([
    {
      "role": "user",
      "content":[
        {
          "type": "text",
          "text": "How is the weather in Paris and London?"
        }
      ]
    }
  ])json");

  // Create the model data processor.
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create());

  // Convert the messages to template inputs.
  nlohmann::ordered_json message_template_input =
      nlohmann::ordered_json::array();
  for (const auto& message : messages) {
    ASSERT_OK_AND_ASSIGN(nlohmann::ordered_json input,
                         processor->MessageToTemplateInput(message));
    message_template_input.push_back(input);
  }

  // Render the template.
  PromptTemplateInput template_input = {.messages = message_template_input,
                                        .add_generation_prompt = true};
  ASSERT_OK_AND_ASSIGN(const std::string rendered_prompt,
                       prompt_template.Apply(template_input));

  // Compare to the expected prompt.
  EXPECT_EQ(rendered_prompt,
            "<|turn>user\n"
            "How is the weather in Paris and London?<turn|>\n"
            "<|turn>model\n");
}

TEST_P(Gemma4RenderTemplateTest, RenderTemplateAssistantTurnTextOnly) {
  const RenderTemplateTestCase& test_case = GetParam();

  // Load the prompt template.
  const std::string test_file_path =
      GetModelPath(test_case.jinja_template_file);
  ASSERT_OK_AND_ASSIGN(const std::string template_content,
                       GetContents(test_file_path));
  PromptTemplate prompt_template(template_content);

  // Create the message history.
  const nlohmann::ordered_json messages = nlohmann::ordered_json::parse(R"json([
    {
      "role": "user",
      "content":[
        {
          "type": "text",
          "text": "How is the weather in Paris and London?"
        }
      ]
    },
    {
      "role": "assistant",
      "content": [
        {
          "type": "text",
          "text": "Sorry, I can't help with that."
        }
      ]
    }
  ])json");

  // Create the model data processor.
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create());

  // Convert the messages to template inputs.
  nlohmann::ordered_json message_template_input =
      nlohmann::ordered_json::array();
  for (const auto& message : messages) {
    ASSERT_OK_AND_ASSIGN(nlohmann::ordered_json input,
                         processor->MessageToTemplateInput(message));
    message_template_input.push_back(input);
  }

  // Render the template.
  PromptTemplateInput template_input = {.messages = message_template_input,
                                        .add_generation_prompt = false};
  ASSERT_OK_AND_ASSIGN(const std::string rendered_prompt,
                       prompt_template.Apply(template_input));

  // Compare to the expected prompt.
  EXPECT_EQ(rendered_prompt,
            "<|turn>user\n"
            "How is the weather in Paris and London?<turn|>\n"
            "<|turn>model\n"
            "Sorry, I can't help with that.<turn|>\n");
}

TEST_P(Gemma4RenderTemplateTest, RenderTemplateWithToolDeclarations) {
  const RenderTemplateTestCase& test_case = GetParam();

  // Load the prompt template.
  const std::string test_file_path =
      GetModelPath(test_case.jinja_template_file);
  ASSERT_OK_AND_ASSIGN(const std::string template_content,
                       GetContents(test_file_path));
  PromptTemplate prompt_template(template_content);

  nlohmann::ordered_json tools = nlohmann::ordered_json::parse(R"json([
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Gets weather information.",
        "parameters": {
          "properties": {
            "location": {
              "description": "Weather location.",
              "nullable": false,
              "type": "string"
            }
          },
          "required": ["location"],
          "type": "object"
        }
      }
    },
    {
      "type": "function",
      "function": {
        "name": "get_stock_price",
        "description": "Gets stock price.",
        "parameters": {
          "properties": {
            "symbol": {
              "description": "Stock symbol.",
              "nullable": false,
              "type": "string"
            }
          },
          "required": ["symbol"],
          "type": "object"
        }
      }
    }
  ])json");

  nlohmann::ordered_json messages = nlohmann::ordered_json::parse(R"json([
    {
      "role": "user",
      "content": [
        {
          "type": "text",
          "text": "How is the weather in Paris and London?"
        }
      ]
    }
  ])json");

  // Create the model data processor.
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create());

  // Format the tools.
  ASSERT_OK_AND_ASSIGN(nlohmann::ordered_json formatted_tools,
                       processor->FormatTools(tools));

  // Render the template.
  PromptTemplateInput template_input = {.messages = messages,
                                        .tools = formatted_tools,
                                        .add_generation_prompt = true};
  ASSERT_OK_AND_ASSIGN(const std::string rendered_prompt,
                       prompt_template.Apply(template_input));

  // Compare to the expected prompt.
  EXPECT_THAT(
      rendered_prompt,
      Eq("<|turn>system\n"
         "<|tool>declaration:get_weather{description:<|\"|>Gets weather "
         "information.<|\"|>,parameters:{properties:{location:{description:<|"
         "\"|>Weather "
         "location.<|\"|>,type:<|\"|>STRING<|\"|>}},required:[<|\"|>location<|"
         "\"|>],type:<|\"|>OBJECT<|\"|>}}<tool|>"
         "<|tool>declaration:get_stock_price{description:<|\"|>Gets stock "
         "price.<|\"|>,parameters:{properties:{symbol:{description:<|\"|>Stock "
         "symbol.<|\"|>,type:<|\"|>STRING<|\"|>}},required:[<|\"|>symbol<|\"|>]"
         ",type:<|\"|>OBJECT<|\"|>}}<tool|><turn|>\n"
         "<|turn>user\nHow is the weather in Paris and London?<turn|>\n"
         "<|turn>model\n"));
}

TEST_P(Gemma4RenderTemplateTest, RenderTemplateWithToolCalls) {
  const RenderTemplateTestCase& test_case = GetParam();

  // Load the prompt template.
  const std::string test_file_path =
      GetModelPath(test_case.jinja_template_file);
  ASSERT_OK_AND_ASSIGN(const std::string template_content,
                       GetContents(test_file_path));
  PromptTemplate prompt_template(template_content);

  // Create the message history.
  const nlohmann::ordered_json messages = nlohmann::ordered_json::parse(R"json([
    {
      "role": "user",
      "content":[
        {
          "type": "text",
          "text": "How is the weather in Paris and London?"
        }
      ]
    },
    {
      "role": "assistant",
      "tool_calls": [
        {
          "type": "function",
          "function": {
            "name": "get_weather",
            "arguments": {
              "location": "Paris"
            }
          }
        },
        {
          "type": "function",
          "function": {
            "name": "get_weather",
            "arguments": {
              "location": "London"
            }
          }
        }
      ]
    }
  ])json");

  // Create the model data processor.
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create());

  // Convert the messages to template inputs.
  nlohmann::ordered_json message_template_input =
      nlohmann::ordered_json::array();
  for (const auto& message : messages) {
    ASSERT_OK_AND_ASSIGN(nlohmann::ordered_json input,
                         processor->MessageToTemplateInput(message));
    message_template_input.push_back(input);
  }

  // Render the template.
  PromptTemplateInput template_input = {.messages = message_template_input,
                                        .add_generation_prompt = false};
  ASSERT_OK_AND_ASSIGN(const std::string rendered_prompt,
                       prompt_template.Apply(template_input));

  // Compare to the expected prompt. The turn ends with the "<|tool_response>"
  // stop token, which decoding keeps in the KV cache.
  EXPECT_EQ(
      rendered_prompt,
      "<|turn>user\n"
      "How is the weather in Paris and London?<turn|>\n"
      "<|turn>model\n"
      "<|tool_call>call:get_weather{location:<|\"|>Paris<|\"|>}<tool_call|>"
      "<|tool_call>call:get_weather{location:<|\"|>London<|\"|>}<tool_call|>"
      "<|tool_response>");
}

TEST_P(Gemma4RenderTemplateTest, RenderTemplateWithToolResponses) {
  const RenderTemplateTestCase& test_case = GetParam();

  // Load the prompt template.
  const std::string test_file_path =
      GetModelPath(test_case.jinja_template_file);
  ASSERT_OK_AND_ASSIGN(const std::string template_content,
                       GetContents(test_file_path));
  PromptTemplate prompt_template(template_content);

  // Create the message history.
  const nlohmann::ordered_json messages = nlohmann::ordered_json::parse(R"json([
    {
      "role": "user",
      "content":[
        {
          "type": "text",
          "text": "How is the weather in Paris and London?"
        }
      ]
    },
    {
      "role": "assistant",
      "tool_calls": [
        {
          "type": "function",
          "function": {
            "name": "get_weather",
            "arguments": {
              "location": "Paris"
            }
          }
        },
        {
          "type": "function",
          "function": {
            "name": "get_weather",
            "arguments": {
              "location": "London"
            }
          }
        }
      ]
    },
    {
      "role": "tool",
      "content": [
        {
          "name": "get_weather",
          "response": {
            "location": "Paris",
            "temperature": 20,
            "unit": "C",
            "weather": "Sunny"
          }
        },
        {
          "name": "get_weather",
          "response": {
            "location": "London",
            "temperature": 15,
            "unit": "C",
            "weather": "Cloudy"
          }
        }
      ]
    }
  ])json");

  // Create the model data processor.
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create());

  // Convert the messages to template inputs.
  nlohmann::ordered_json message_template_input =
      nlohmann::ordered_json::array();
  for (const auto& message : messages) {
    ASSERT_OK_AND_ASSIGN(nlohmann::ordered_json input,
                         processor->MessageToTemplateInput(message));
    message_template_input.push_back(input);
  }

  // Render the template.
  PromptTemplateInput template_input = {.messages = message_template_input,
                                        .add_generation_prompt = true};
  ASSERT_OK_AND_ASSIGN(const std::string rendered_prompt,
                       prompt_template.Apply(template_input));

  // Compare to the expected prompt.
  //
  // Note that the generation prompt is suppressed after the tool response,
  // despite add_generation_prompt = true.
  EXPECT_EQ(
      rendered_prompt,
      "<|turn>user\n"
      "How is the weather in Paris and London?<turn|>\n"
      "<|turn>model\n"
      "<|tool_call>call:get_weather{location:<|\"|>Paris<|\"|>}<tool_call|>"
      "<|tool_call>call:get_weather{location:<|\"|>London<|\"|>}<tool_call|>"
      "<|tool_response>response:get_weather{location:<|\"|>Paris<|\"|>,"
      "temperature:20,unit:<|\"|>C<|\"|>,weather:<|\"|>Sunny<|\"|>}<tool_"
      "response|>"
      "<|tool_response>response:get_weather{location:<|\"|>London<|\"|>,"
      "temperature:15,unit:<|\"|>C<|\"|>,weather:<|\"|>Cloudy<|\"|>}<tool_"
      "response|>");
}

TEST_P(Gemma4RenderTemplateTest, RenderTemplateWithMultipleToolMessages) {
  const RenderTemplateTestCase& test_case = GetParam();

  // Load the prompt template.
  const std::string test_file_path =
      GetModelPath(test_case.jinja_template_file);
  ASSERT_OK_AND_ASSIGN(const std::string template_content,
                       GetContents(test_file_path));
  PromptTemplate prompt_template(template_content);

  // Create the message history.
  const nlohmann::ordered_json messages = nlohmann::ordered_json::parse(R"json([
    {
      "role": "user",
      "content":[
        {
          "type": "text",
          "text": "How is the weather in Paris and London?"
        }
      ]
    },
    {
      "role": "assistant",
      "tool_calls": [
        {
          "type": "function",
          "function": {
            "name": "get_weather",
            "arguments": {
              "location": "Paris"
            }
          }
        },
        {
          "type": "function",
          "function": {
            "name": "get_weather",
            "arguments": {
              "location": "London"
            }
          }
        }
      ]
    },
    {
      "role": "tool",
      "content": {
        "name": "get_weather",
        "response": {
          "location": "Paris",
          "temperature": 20,
          "unit": "C",
          "weather": "Sunny"
        }
      }
    },
    {
      "role": "tool",
      "content": {
        "name": "get_weather",
        "response": {
          "location": "London",
          "temperature": 15,
          "unit": "C",
          "weather": "Cloudy"
        }
      }
    }
  ])json");

  // Create the model data processor.
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create());

  // Convert the messages to template inputs.
  nlohmann::ordered_json message_template_input =
      nlohmann::ordered_json::array();
  for (const auto& message : messages) {
    ASSERT_OK_AND_ASSIGN(nlohmann::ordered_json input,
                         processor->MessageToTemplateInput(message));
    message_template_input.push_back(input);
  }

  // Render the template.
  PromptTemplateInput template_input = {.messages = message_template_input,
                                        .add_generation_prompt = true};
  ASSERT_OK_AND_ASSIGN(const std::string rendered_prompt,
                       prompt_template.Apply(template_input));

  // Compare to the expected prompt.
  //
  // Note that the generation prompt is suppressed after the tool response,
  // despite add_generation_prompt = true.
  EXPECT_EQ(
      rendered_prompt,
      "<|turn>user\n"
      "How is the weather in Paris and London?<turn|>\n"
      "<|turn>model\n"
      "<|tool_call>call:get_weather{location:<|\"|>Paris<|\"|>}<tool_call|>"
      "<|tool_call>call:get_weather{location:<|\"|>London<|\"|>}<tool_call|>"
      "<|tool_response>response:get_weather{location:<|\"|>Paris<|\"|>,"
      "temperature:20,unit:<|\"|>C<|\"|>,weather:<|\"|>Sunny<|\"|>}<tool_"
      "response|>"
      "<|tool_response>response:get_weather{location:<|\"|>London<|\"|>,"
      "temperature:15,unit:<|\"|>C<|\"|>,weather:<|\"|>Cloudy<|\"|>}<tool_"
      "response|>");
}

TEST_P(Gemma4RenderTemplateTest,
       RenderTemplateWithModelResponseAfterToolResponse) {
  const RenderTemplateTestCase& test_case = GetParam();

  // Load the prompt template.
  const std::string test_file_path =
      GetModelPath(test_case.jinja_template_file);
  ASSERT_OK_AND_ASSIGN(const std::string template_content,
                       GetContents(test_file_path));
  PromptTemplate prompt_template(template_content);

  // Create the message history.
  const nlohmann::ordered_json messages = nlohmann::ordered_json::parse(R"json([
    {
      "role": "user",
      "content":[
        {
          "type": "text",
          "text": "How is the weather in Paris and London?"
        }
      ]
    },
    {
      "role": "assistant",
      "tool_calls": [
        {
          "type": "function",
          "function": {
            "name": "get_weather",
            "arguments": {
              "location": "Paris"
            }
          }
        },
        {
          "type": "function",
          "function": {
            "name": "get_weather",
            "arguments": {
              "location": "London"
            }
          }
        }
      ]
    },
    {
      "role": "tool",
      "content": [
        {
          "name": "get_weather",
          "response": {
            "location": "Paris",
            "temperature": 20,
            "unit": "C",
            "weather": "Sunny"
          }
        },
        {
          "name": "get_weather",
          "response": {
            "location": "London",
            "temperature": 15,
            "unit": "C",
            "weather": "Cloudy"
          }
        }
      ]
    },
    {
      "role": "assistant",
      "content": [
        {
          "type": "text",
          "text": "The weather in Paris is sunny and the weather in London is cloudy."
        }
      ]
    }
  ])json");

  // Create the model data processor.
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create());

  // Convert the messages to template inputs.
  nlohmann::ordered_json message_template_input =
      nlohmann::ordered_json::array();
  for (const auto& message : messages) {
    ASSERT_OK_AND_ASSIGN(nlohmann::ordered_json input,
                         processor->MessageToTemplateInput(message));
    message_template_input.push_back(input);
  }

  // Render the template.
  PromptTemplateInput template_input = {.messages = message_template_input,
                                        .add_generation_prompt = false};
  ASSERT_OK_AND_ASSIGN(const std::string rendered_prompt,
                       prompt_template.Apply(template_input));

  // Compare to the expected prompt.
  EXPECT_EQ(
      rendered_prompt,
      "<|turn>user\n"
      "How is the weather in Paris and London?<turn|>\n"
      "<|turn>model\n"
      "<|tool_call>call:get_weather{location:<|\"|>Paris<|\"|>}<tool_call|>"
      "<|tool_call>call:get_weather{location:<|\"|>London<|\"|>}<tool_call|>"
      "<|tool_response>response:get_weather{location:<|\"|>Paris<|\"|>,"
      "temperature:20,unit:<|\"|>C<|\"|>,weather:<|\"|>Sunny<|\"|>}<tool_"
      "response|>"
      "<|tool_response>response:get_weather{location:<|\"|>London<|\"|>,"
      "temperature:15,unit:<|\"|>C<|\"|>,weather:<|\"|>Cloudy<|\"|>}<tool_"
      "response|>"
      "The weather in Paris is sunny and the weather in London is "
      "cloudy.<turn|>\n");
}

TEST_P(Gemma4RenderTemplateTest, RenderTemplateWithEmptyAssistantMessage) {
  const RenderTemplateTestCase& test_case = GetParam();

  // Load the prompt template.
  const std::string test_file_path =
      GetModelPath(test_case.jinja_template_file);
  ASSERT_OK_AND_ASSIGN(const std::string template_content,
                       GetContents(test_file_path));
  PromptTemplate prompt_template(template_content);

  // Create the message history.
  const nlohmann::ordered_json messages = nlohmann::ordered_json::parse(R"json([
    {
      "role": "user",
      "content":[
        {
          "type": "text",
          "text": "How is the weather in Paris?"
        }
      ]
    },
    {
      "role": "assistant",
      "tool_calls": [
        {
          "type": "function",
          "function": {
            "name": "get_weather",
            "arguments": {
              "location": "Paris"
            }
          }
        }
      ]
    },
    {
      "role": "tool",
      "content": [
        {
          "name": "get_weather",
          "response": {
            "location": "Paris",
            "temperature": 20,
            "unit": "C",
            "weather": "Sunny"
          }
        }
      ]
    },
    {
      "role": "assistant"
    },
    {
      "role": "user",
      "content":[
        {
          "type": "text",
          "text": "How is the weather in New York?"
        }
      ]
    }
  ])json");

  // Create the model data processor.
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create());

  // Convert the messages to template inputs.
  nlohmann::ordered_json message_template_input =
      nlohmann::ordered_json::array();
  for (const auto& message : messages) {
    ASSERT_OK_AND_ASSIGN(nlohmann::ordered_json input,
                         processor->MessageToTemplateInput(message));
    message_template_input.push_back(input);
  }

  // Render the template.
  PromptTemplateInput template_input = {.messages = message_template_input,
                                        .add_generation_prompt = true};
  ASSERT_OK_AND_ASSIGN(const std::string rendered_prompt,
                       prompt_template.Apply(template_input));

  // Compare to the expected prompt.
  EXPECT_EQ(
      rendered_prompt,
      "<|turn>user\n"
      "How is the weather in Paris?<turn|>\n"
      "<|turn>model\n"
      "<|tool_call>call:get_weather{location:<|\"|>Paris<|\"|>}<tool_"
      "call|><|tool_response>response:get_weather{location:<|\"|>Paris<|\"|>,"
      "temperature:20,unit:<|\"|>C<|\"|>,weather:<|\"|>Sunny<|\"|>}<tool_"
      "response|><turn|>\n"
      "<|turn>user\n"
      "How is the weather in New York?<turn|>\n"
      "<|turn>model\n");
}

INSTANTIATE_TEST_SUITE_P(
    FcFormatCodeOrTemplate, Gemma4RenderTemplateTest,
    testing::ValuesIn<RenderTemplateTestCase>({
        {.jinja_template_file = "gemma4/chat_template_e2b_e4b.jinja"},
    }));

}  // namespace

INSTANTIATE_TEST_SUITE_P(Gemma4DataProcessorImageTests,
                         Gemma4DataProcessorImageTest,
                         ::testing::Values("apple.bmp", "apple.png"));

}  // namespace litert::lm
