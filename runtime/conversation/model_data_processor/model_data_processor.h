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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_MODEL_DATA_PROCESSOR_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_MODEL_DATA_PROCESSOR_H_

#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "runtime/components/constrained_decoding/constraint.h"
#include "runtime/components/constrained_decoding/tool_choice.h"
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/config_registry.h"
#include "runtime/conversation/model_data_processor/data_utils.h"
#include "runtime/engine/io_types.h"
#include "support/preprocessor/audio_preprocessor.h"
#include "support/preprocessor/audio_preprocessor_miniaudio.h"
#include "support/preprocessor/image_preprocessor.h"
#include "support/preprocessor/stb_image_preprocessor.h"
#include "support/tokenizer/sentencepiece_tokenizer.h"
#include "support/tokenizer/tokenizer.h"

namespace litert::lm {

using ::litert::support::AudioPreprocessor;
using ::litert::support::AudioPreprocessorConfig;
using ::litert::support::AudioPreprocessorMiniAudio;
using ::litert::support::ImagePreprocessor;
using ::litert::support::ImagePreprocessParameter;
using ::litert::support::SentencePieceTokenizer;
using ::litert::support::StbImagePreprocessor;
using ::litert::support::Tokenizer;
using ::litert::support::TokenizerType;

// ModelDataProcessor is a model-specific component that converts between the
// generic Json messages and the Litert LM InputData type.
class ModelDataProcessor {
 public:
  virtual ~ModelDataProcessor() = default;

  // Converts a rendered template prompt and a list of messages to a vector of
  // InputData, which is the input to the LLM Session.
  virtual absl::StatusOr<std::vector<InputData>> ToInputDataVector(
      const std::string& rendered_template_prompt,
      const nlohmann::ordered_json& messages,
      const DataProcessorArguments& args) const = 0;

  // Returns `args` with dry run enabled, for converting messages with
  // ToInputDataVector() only to count the tokens they consume. In a dry run,
  // model data processors may skip the expensive parts of media preprocessing
  // (e.g. image decoding, audio feature extraction) and return InputData that
  // only carries what CalculateInputDataTokens() needs. The result must not be
  // fed to the LLM Session.
  //
  // Defaults to returning `args` unchanged, i.e. a full conversion.
  virtual absl::StatusOr<DataProcessorArguments> WithDryRun(
      const DataProcessorArguments& args) const {
    return args;
  }

  // Converts a list of responses from the LLM Session to a Message, which is
  // the output to the user.
  virtual absl::StatusOr<Message> ToMessage(
      const Responses& responses, const DataProcessorArguments& args) const = 0;

  // Converts a message into the Jinja template input for that message.
  //
  // Although the message is already a JSON object, some models require
  // additional processing to convert the message into the input needed by the
  // Jinja template.
  //
  // For example, messages represent tool calls as a list of JSON objects, but a
  // model's Jinja template may expect the tool calls to already be formatted
  // in a particular tool calling syntax.
  //
  // By default, this normalizes the message content to a list of multimodal
  // parts using NormalizeMessageContent. Models that require specific tool
  // syntax formatting (e.g. Gemma 3, Function Gemma) can override this method.
  virtual absl::StatusOr<nlohmann::ordered_json> MessageToTemplateInput(
      const nlohmann::ordered_json& message) const {
    return NormalizeMessageContent(message);
  }

  // Returns whether a dummy empty user message should be appended to the
  // preface when rendering single-turn templates. Used for Gemma 3 templates.
  virtual bool PushDummyUserMessageToPreface() const { return false; }

  // Formats the provided tools to be inserted into the system/developer
  // instruction of the prompt.
  virtual absl::StatusOr<nlohmann::ordered_json> FormatTools(
      const nlohmann::ordered_json& tools) const {
    return tools;
  }

  // Creates a constraint from the given tools and tool choice. The constraint
  // is used for constrained decoding. It is created from the tools defined in
  // the preface, if any. Without a tool choice, the model's default tool call
  // mode is used.
  virtual absl::StatusOr<std::unique_ptr<Constraint>> CreateConstraint(
      const nlohmann::ordered_json& tools,
      std::optional<ToolChoice> tool_choice) const {
    return CreateConstraint(tools);
  }

  virtual absl::StatusOr<std::unique_ptr<Constraint>> CreateConstraint(
      const nlohmann::ordered_json& tools) const {
    return absl::UnimplementedError("CreateConstraint is not implemented.");
  }

  // Returns the start of tool call blocks.
  virtual absl::string_view CodeFenceStart() const { return ""; }

  // Returns the end of tool call blocks.
  virtual absl::string_view CodeFenceEnd() const { return ""; }

  // Optional start/end delimiters wrapping normal text content segments in the
  // model's raw output (e.g. `<|message_model|><|content_text|>` and
  // `<|end_message|>`). When both are non-empty, streaming strips these
  // delimiters and emits the inner text as normal content.
  virtual absl::string_view TextContentStart() const { return ""; }
  virtual absl::string_view TextContentEnd() const { return ""; }

  // Clones the state of the other model data processor.
  virtual absl::Status CloneState(const ModelDataProcessor& other) = 0;

  // Sets whether to return an error status when a tool call fails to parse.
  void SetReturnErrorOnParseFailure(bool return_error_on_parse_failure) {
    return_error_on_parse_failure_ = return_error_on_parse_failure;
  }

  // Returns whether to return an error status when a tool call fails to parse.
  bool ReturnErrorOnParseFailure() const {
    return return_error_on_parse_failure_;
  }

  // Sets whether loading media from filesystem paths ("path") is allowed.
  void SetAllowFilePaths(bool allow_file_paths) {
    file_path_access_ = allow_file_paths ? FilePathAccess::kAllowed
                                         : FilePathAccess::kDisabled;
  }

  // Sets whether loading media from filesystem paths ("path") is allowed.
  void SetFilePathAccess(FilePathAccess file_path_access) {
    file_path_access_ = file_path_access;
  }

  // Returns whether loading media from filesystem paths ("path") is allowed.
  FilePathAccess GetFilePathAccess() const { return file_path_access_; }

 private:
  bool return_error_on_parse_failure_ = true;
  FilePathAccess file_path_access_ = FilePathAccess::kAllowed;
};

// TypeSafeModelDataProcessor is a ModelDataProcessor that expects a specific
// type of arguments. It guarantees that the model data processor will only be
// called with the expected arguments type.
//
// The model data processor should overwrite the ToInputDataVectorImpl and
// ToMessageImpl to handle the model-specific logic.
template <typename ExpectedConfigT, typename ExpectedArgsT>
class TypeSafeModelDataProcessor : public ModelDataProcessor {
 public:
  // Converts a rendered template prompt and a list of messages to a vector of
  // InputData, with arguments type validated.
  absl::StatusOr<std::vector<InputData>> ToInputDataVector(
      const std::string& rendered_template_prompt,
      const nlohmann::ordered_json& messages,
      const DataProcessorArguments& args) const final {
    if (std::holds_alternative<ExpectedArgsT>(args)) {
      return this->ToInputDataVectorImpl(rendered_template_prompt, messages,
                                         std::get<ExpectedArgsT>(args));
    } else if (std::holds_alternative<std::monostate>(args)) {
      return this->ToInputDataVectorImpl(rendered_template_prompt, messages,
                                         ExpectedArgsT{});
    }
    return absl::InvalidArgumentError(
        "DataProcessorArguments does not hold the expected type");
  }

  // Returns `args` as ExpectedArgsT with dry run enabled, if ExpectedArgsT
  // supports dry runs (i.e. has a `bool dry_run` field). An empty `args`
  // (std::monostate) is treated as default ExpectedArgsT.
  absl::StatusOr<DataProcessorArguments> WithDryRun(
      const DataProcessorArguments& args) const final {
    ExpectedArgsT typed_args;
    if (std::holds_alternative<ExpectedArgsT>(args)) {
      typed_args = std::get<ExpectedArgsT>(args);
    } else if (!std::holds_alternative<std::monostate>(args)) {
      return absl::InvalidArgumentError(
          "DataProcessorArguments does not hold the expected type");
    }
    if constexpr (requires { typed_args.dry_run = true; }) {
      typed_args.dry_run = true;
    }
    return typed_args;
  }

  // Converts a list of responses from the LLM Session to a Message, with
  // arguments type validated.
  absl::StatusOr<Message> ToMessage(
      const Responses& responses,
      const DataProcessorArguments& args) const final {
    if (std::holds_alternative<ExpectedArgsT>(args)) {
      return this->ToMessageImpl(responses, std::get<ExpectedArgsT>(args));
    } else if (std::holds_alternative<std::monostate>(args)) {
      return this->ToMessageImpl(responses, ExpectedArgsT{});
    }
    return absl::InvalidArgumentError(
        "DataProcessorArguments does not hold the expected type");
  }

  // Returns the config of the model data processor.
  virtual const ExpectedConfigT& GetConfig() const = 0;

  // Clones the state of the other model data processor.
  absl::Status CloneState(const ModelDataProcessor& other) final {
    const auto* typed_other = dynamic_cast<
        const TypeSafeModelDataProcessor<ExpectedConfigT, ExpectedArgsT>*>(
        &other);
    if (typed_other == nullptr) {
      return absl::InvalidArgumentError(
          "The other ModelDataProcessor is not of the expected type.");
    }
    SetReturnErrorOnParseFailure(typed_other->ReturnErrorOnParseFailure());
    SetFilePathAccess(typed_other->GetFilePathAccess());
    return this->CloneStateImpl(*typed_other);
  }

 private:
  virtual absl::StatusOr<std::vector<InputData>> ToInputDataVectorImpl(
      const std::string& rendered_template_prompt,
      const nlohmann::ordered_json& messages,
      const ExpectedArgsT& typed_args) const {
    std::vector<InputData> input_data;
    input_data.emplace_back(InputText(rendered_template_prompt));
    return input_data;
  }

  virtual absl::StatusOr<Message> ToMessageImpl(
      const Responses& responses, const ExpectedArgsT& typed_args) const {
    absl::string_view response_text = responses.GetTexts()[0];
    return nlohmann::ordered_json::object(
        {{"role", "assistant"},
         {"content",
          nlohmann::ordered_json::array(
              {{{"type", "text"}, {"text", std::string(response_text)}}})}});
  }

  virtual absl::Status CloneStateImpl(
      const TypeSafeModelDataProcessor<ExpectedConfigT, ExpectedArgsT>& other) {
    return absl::OkStatus();
  }
};

// Registry for ModelDataProcessor implementations.
class ModelDataProcessorRegistry {
 public:
  using Creator =
      std::function<absl::StatusOr<std::unique_ptr<ModelDataProcessor>>(
          const DataProcessorConfig& config, std::optional<Preface> preface,
          const Tokenizer* tokenizer,
          const std::vector<std::vector<int>>& stop_token_ids,
          bool enable_constrained_decoding)>;

  static ModelDataProcessorRegistry& Instance() {
    static absl::NoDestructor<ModelDataProcessorRegistry> instance;
    return *instance;
  }

  template <typename ProcessorT, typename ConfigT>
  bool Register() {
    auto [it, inserted] = creators_.try_emplace(
        VariantIndex<ConfigT>(),
        [](const DataProcessorConfig& config, std::optional<Preface> preface,
           const Tokenizer* tokenizer,
           const std::vector<std::vector<int>>& stop_token_ids,
           bool enable_constrained_decoding)
            -> absl::StatusOr<std::unique_ptr<ModelDataProcessor>> {
          const auto& typed_config = std::get<ConfigT>(config);
          if constexpr (requires {
                          ProcessorT::Create(typed_config, std::move(preface),
                                             tokenizer, stop_token_ids,
                                             enable_constrained_decoding);
                        }) {
            return ProcessorT::Create(typed_config, std::move(preface),
                                      tokenizer, stop_token_ids,
                                      enable_constrained_decoding);
          } else if constexpr (requires {
                                 ProcessorT::Create(typed_config,
                                                    std::move(preface));
                               }) {
            return ProcessorT::Create(typed_config, std::move(preface));
          } else if constexpr (requires { ProcessorT::Create(typed_config); }) {
            return ProcessorT::Create(typed_config);
          } else {
            static_assert(sizeof(ProcessorT) == 0,
                          "ProcessorT::Create does not match any known factory "
                          "overload.");
          }
        });
    return inserted;
  }

  absl::StatusOr<std::unique_ptr<ModelDataProcessor>> Create(
      const DataProcessorConfig& config, std::optional<Preface> preface,
      const Tokenizer* tokenizer,
      const std::vector<std::vector<int>>& stop_token_ids,
      bool enable_constrained_decoding) const {
    auto it = creators_.find(config.index());
    if (it == creators_.end()) {
      return absl::UnimplementedError(
          "ModelDataProcessor for the requested model family is not registered "
          "or is disabled in this build.");
    }
    return it->second(config, std::move(preface), tokenizer, stop_token_ids,
                      enable_constrained_decoding);
  }

 private:
  template <typename ConfigT, size_t I = 0>
  static constexpr size_t VariantIndex() {
    static_assert(I < std::variant_size_v<DataProcessorConfig>,
                  "ConfigT is not an alternative of DataProcessorConfig");
    if constexpr (std::is_same_v<
                      ConfigT,
                      std::variant_alternative_t<I, DataProcessorConfig>>) {
      return I;
    } else {
      return VariantIndex<ConfigT, I + 1>();
    }
  }

  // Note: Do not use absl::flat_hash_map here, as its control block pointers
  // may differ across Windows DLL boundaries (see b/508692203).
  std::unordered_map<size_t, Creator> creators_;
};

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_MODEL_DATA_PROCESSOR_H_
