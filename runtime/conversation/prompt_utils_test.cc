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

#include "runtime/conversation/prompt_utils.h"

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "runtime/components/prompt_template.h"
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/gemma3_data_processor.h"
#include "runtime/conversation/model_data_processor/gemma4_data_processor.h"
#include "runtime/conversation/template_conformance_test_lib.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm {
namespace {

using ::testing::HasSubstr;
using ::testing::status::StatusIs;
using json = nlohmann::ordered_json;

std::string ReadTestdataTemplate(absl::string_view filename) {
  constexpr absl::string_view kTestdataDir =
      "litert_lm/runtime/components/testdata/";
  const std::string path = testing::SrcDir() + "/" + std::string(kTestdataDir) +
                           std::string(filename);
  std::ifstream file(path);
  EXPECT_TRUE(file.is_open()) << "Failed to open template: " << path;
  std::ostringstream buffer;
  buffer << file.rdbuf();
  return buffer.str();
}

TEST(PromptUtilsTest, StripBlobsFromTemplateInput_Messages) {
  PromptTemplateInput input{
      .messages = json::array({
          json::object({
              {"role", "user"},
              {"content",
               json::array({
                   json::object({{"type", "text"}, {"text", "hello"}}),
                   json::object({{"type", "image"},
                                 {"blob", "LARGE_BLOB_DATA"},
                                 {"path", "path/to/img"}}),
               })},
          }),
      }),
  };

  StripBlobsFromTemplateInput(input);

  // Verify blob is removed.
  const auto& parts = input.messages[0]["content"];
  EXPECT_EQ(parts[0]["type"], "text");
  EXPECT_EQ(parts[0]["text"], "hello");
  EXPECT_FALSE(parts[0].contains("blob"));

  EXPECT_EQ(parts[1]["type"], "image");
  EXPECT_EQ(parts[1]["path"], "path/to/img");
  EXPECT_FALSE(parts[1].contains("blob"));
}

TEST(PromptUtilsTest, StripBlobsFromTemplateInput_ExtraContextMessage) {
  PromptTemplateInput input{
      .extra_context = json::object({
          {"message",
           json::object({
               {"role", "user"},
               {"content", json::array({
                               json::object({{"type", "image"},
                                             {"blob", "LARGE_BLOB_DATA"}}),
                           })},
           })},
      }),
  };

  StripBlobsFromTemplateInput(input);

  // Verify blob is removed.
  const auto& content = input.extra_context["message"]["content"];
  EXPECT_EQ(content[0]["type"], "image");
  EXPECT_FALSE(content[0].contains("blob"));
}

TEST(PromptUtilsTest, RenderSingleTurnTemplate_DummyUserMessageNormalized) {
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma3DataProcessor::Create());
  PromptTemplate prompt_template(
      "{% for msg in messages %}"
      "{{ msg.role }}:{% for part in msg.content %}[{{ part.type }}:{{ "
      "part.text }}]{% endfor %}|"
      "{% endfor %}");
  std::vector<Message> history;
  Preface preface = JsonPreface{
      .messages = {{{"role", "system"}, {"content", "System prompt"}}}};
  ASSERT_OK_AND_ASSIGN(
      auto result, RenderSingleTurnTemplate(
                       *processor, history, preface, Message(), prompt_template,
                       /*current_is_appending_message=*/false,
                       /*append_message=*/false));
  EXPECT_EQ(result.text, "system:[text:System prompt]|user:|");
}

TEST(PromptUtilsTest,
     FillPrefaceForPromptTemplateInputRejectsNonArrayMessages) {
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma3DataProcessor::Create());
  // Two pairs of braces construct a JSON object rather than an array of
  // message objects; this must fail loudly instead of silently dropping the
  // preface.
  Preface preface =
      JsonPreface{.messages = {{"role", "system"}, {"content", "Be concise."}}};
  PromptTemplateInput tmpl_input;
  EXPECT_THAT(
      FillPrefaceForPromptTemplateInput(preface, processor.get(), tmpl_input),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("JsonPreface.messages")));
}

TEST(PromptUtilsTest,
     FillPrefaceForPromptTemplateInputRejectsNonObjectMessageElement) {
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma3DataProcessor::Create());
  Preface preface = JsonPreface{.messages = json::array({"not an object"})};
  PromptTemplateInput tmpl_input;
  EXPECT_THAT(
      FillPrefaceForPromptTemplateInput(preface, processor.get(), tmpl_input),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("JsonPreface.messages")));
}

TEST(PromptUtilsTest, FillPrefaceForPromptTemplateInputRejectsNonArrayTools) {
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma3DataProcessor::Create());
  Preface preface = JsonPreface{.tools = json::object({{"name", "tool"}})};
  PromptTemplateInput tmpl_input;
  EXPECT_THAT(
      FillPrefaceForPromptTemplateInput(preface, processor.get(), tmpl_input),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("JsonPreface.tools")));
}

TEST(PromptUtilsTest,
     FillPrefaceForPromptTemplateInputRejectsNonObjectExtraContext) {
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma3DataProcessor::Create());
  Preface preface = JsonPreface{.extra_context = json::array({"bad"})};
  PromptTemplateInput tmpl_input;
  EXPECT_THAT(
      FillPrefaceForPromptTemplateInput(preface, processor.get(), tmpl_input),
      StatusIs(absl::StatusCode::kInvalidArgument,
               HasSubstr("JsonPreface.extra_context")));
}

TEST(PromptUtilsTest, FillPrefaceForPromptTemplateInputAcceptsValidPreface) {
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma3DataProcessor::Create());
  Preface preface = JsonPreface{
      .messages =
          json::array({{{"role", "system"}, {"content", "Be concise."}}}),
      .tools = json::array(),
      .extra_context = json::object({{"enable_thinking", false}})};
  PromptTemplateInput tmpl_input;
  ASSERT_OK(
      FillPrefaceForPromptTemplateInput(preface, processor.get(), tmpl_input));
  ASSERT_EQ(tmpl_input.messages.size(), 1);
  EXPECT_EQ(tmpl_input.messages[0]["role"], "system");
  EXPECT_EQ(tmpl_input.extra_context["enable_thinking"], false);
}

TEST(PromptUtilsTest, RenderSingleTurnTemplate_RejectsMissingOrInvalidRole) {
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma3DataProcessor::Create());
  PromptTemplate prompt_template(
      "{% if is_first_part %}<start:{{ message.role | default('none') }}>{% "
      "endif %}"
      "{% for part in message.content %}{{ part.text }}{% endfor %}"
      "{% if is_last_part %}<end>{% endif %}");
  Preface preface = JsonPreface{};
  std::vector<Message> history_with_role = {
      Message{{"role", "user"}, {"content", "first"}},
  };

  for (const Message& invalid_message : {
           Message{{"content", "second"}},
           Message{{"role", ""}, {"content", "second"}},
           Message{{"role", 123}, {"content", "second"}},
       }) {
    EXPECT_THAT(
        RenderSingleTurnTemplate(*processor, history_with_role, preface,
                                 invalid_message, prompt_template,
                                 /*current_is_appending_message=*/true,
                                 /*append_message=*/false),
        StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("role")));
  }

  // Defensive guard: if history manually contains a pending message without
  // "role", rendering skips emitting a closing turn and does not crash.
  std::vector<Message> history_missing_role = {
      Message{{"content", "first"}},
  };
  ASSERT_OK_AND_ASSIGN(
      auto res,
      RenderSingleTurnTemplate(*processor, history_missing_role, preface,
                               Message{{"role", "user"}, {"content", "second"}},
                               prompt_template,
                               /*current_is_appending_message=*/true,
                               /*append_message=*/false));
  EXPECT_EQ(res.text, "second<end>");
  EXPECT_FALSE(res.is_appending_message);
}

TEST(PromptUtilsTest, Gemma4E2bE4bMultiPrefillTemplateConformance) {
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create(
                                           {}, MakeConformanceToolsPreface()));
  PromptTemplate prompt_template(
      ReadTestdataTemplate("google-gemma-4-multi-prefill.jinja"));
  PromptTemplateConformanceOptions options{
      .supports_tools = true,
      .supports_image = true,
      .supports_audio = true,
      .supports_thinking = true,
      .expects_empty_thought_when_not_thinking = false,
  };
  EXPECT_OK(
      VerifyPromptTemplateConformance(prompt_template, *processor, options));
}

TEST(PromptUtilsTest, Gemma412bMultiPrefillTemplateConformance) {
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create(
                                           {}, MakeConformanceToolsPreface()));
  PromptTemplate prompt_template(
      ReadTestdataTemplate("google-gemma-4-12b-multi-prefill.jinja"));
  PromptTemplateConformanceOptions options{
      .supports_tools = true,
      .supports_image = true,
      .supports_audio = true,
      .supports_thinking = true,
      .expects_empty_thought_when_not_thinking = true,
  };
  EXPECT_OK(
      VerifyPromptTemplateConformance(prompt_template, *processor, options));
}

TEST(PromptUtilsTest, ConformanceRejectsMissingSingleTurnCapability) {
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create());
  PromptTemplate prompt_template(
      "{% for msg in messages %}{{ msg.role }}{% endfor %}");
  EXPECT_THAT(
      VerifyPromptTemplateConformance(prompt_template, *processor,
                                      PromptTemplateConformanceOptions{}),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("supports_single_turn")));
}

TEST(PromptUtilsTest, ConformanceRejectsSyntaxError) {
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create());
  PromptTemplate prompt_template("{# is_appending_to_prefill #}{% if unclosed");
  EXPECT_FALSE(
      VerifyPromptTemplateConformance(prompt_template, *processor,
                                      PromptTemplateConformanceOptions{})
          .ok());
}

TEST(PromptUtilsTest, ConformanceRejectsCommentOnlySingleTurnTemplate) {
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create());
  PromptTemplate prompt_template("{# is_appending_to_prefill #}<|turn>model\n");
  EXPECT_THAT(
      VerifyPromptTemplateConformance(prompt_template, *processor,
                                      PromptTemplateConformanceOptions{}),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("omitted user text")));
}

TEST(PromptUtilsTest, ConformanceRejectsEmptyThoughtMismatch) {
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create(
                                           {}, MakeConformanceToolsPreface()));
  PromptTemplate prompt_template(
      ReadTestdataTemplate("google-gemma-4-multi-prefill.jinja"));
  PromptTemplateConformanceOptions options{
      .supports_tools = true,
      .supports_image = true,
      .supports_audio = true,
      .supports_thinking = true,
      .expects_empty_thought_when_not_thinking = true,
  };
  EXPECT_THAT(
      VerifyPromptTemplateConformance(prompt_template, *processor, options),
      StatusIs(absl::StatusCode::kFailedPrecondition,
               HasSubstr("Empty-thought marker mismatch")));
}

TEST(PromptUtilsTest, ConformanceRejectsNonEquivalentMultiPrefill) {
  ASSERT_OK_AND_ASSIGN(auto processor, Gemma4DataProcessor::Create());
  // Renders correctly for single-turn smoke, system+user, and text-only, but
  // inserts a divergent separator when `is_appending_to_prefill` is true.
  PromptTemplate prompt_template(
      "{%- if is_appending_to_prefill -%}"
      "{%- if is_first_part -%}U:{%- endif -%}"
      "{%- for p in message.content -%}{{ p.text }}{%- endfor -%}"
      "{%- if is_last_part -%}!{%- endif -%}"
      "{%- else -%}"
      "{%- for m in messages -%}"
      "{{ m.role }}:{%- for p in m.content -%}{{ p.text }}{%- endfor -%};"
      "{%- endfor -%}"
      "{%- endif -%}");
  PromptTemplateConformanceOptions options{
      .supports_tools = false,
      .supports_image = false,
      .supports_audio = false,
      .supports_thinking = false,
  };
  EXPECT_THAT(
      VerifyPromptTemplateConformance(prompt_template, *processor, options),
      StatusIs(absl::StatusCode::kFailedPrecondition, HasSubstr("diverged")));
}
}  // namespace
}  // namespace litert::lm
