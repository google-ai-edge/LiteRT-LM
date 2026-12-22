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

#include "runtime/conversation/model_data_processor/data_utils.h"

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>

#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/escaping.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "runtime/components/tool_use/parser_utils.h"
#include "runtime/conversation/io_types.h"
#include "runtime/util/memory_mapped_file.h"
#include "runtime/util/status_macros.h"

namespace litert::lm {

using ::nlohmann::ordered_json;

absl::StatusOr<std::unique_ptr<MemoryMappedFile>> LoadMediaBytes(
    const ordered_json& item, FilePathAccess file_path_access) {
  if (item.contains("path")) {
    if (file_path_access != FilePathAccess::kAllowed) {
      return absl::InvalidArgumentError(
          "Loading content from a filesystem 'path' is disabled; "
          "use 'blob' with base64-encoded data instead.");
    }
    if (!item["path"].is_string()) {
      return absl::InvalidArgumentError("Media `path` must be a string.");
    }
    return MemoryMappedFile::Create(item["path"].get<std::string>());
  }
  if (item.contains("blob")) {
    if (item["blob"].is_binary()) {
      const auto& blob = item["blob"].get_binary();
      return InMemoryFile::Create(
          std::string(reinterpret_cast<const char*>(blob.data()), blob.size()));
    }
    if (!item["blob"].is_string()) {
      return absl::InvalidArgumentError(
          "Media `blob` must be a base64 string or binary value.");
    }
    std::string blob;
    if (!absl::Base64Unescape(item["blob"].get_ref<const std::string&>(),
                              &blob)) {
      return absl::InvalidArgumentError("Failed to decode base64 blob.");
    }
    return InMemoryFile::Create(std::move(blob));
  }
  return absl::InvalidArgumentError("Media item must contain a path or blob.");
}

absl::StatusOr<std::unique_ptr<MemoryMappedFile>> LoadItemData(
    const ordered_json& item, FilePathAccess file_path_access) {
  if (!item.contains("type")) {
    // If `item` doesn't contain a type, it won't be loaded.
    return nullptr;
  }
  if (!item["type"].is_string()) {
    return absl::InvalidArgumentError("Item `type` must be a string.");
  }
  if (item["type"] == "text") {
    if (!item.contains("text") || !item["text"].is_string()) {
      return absl::InvalidArgumentError(
          "Text item `text` must be a string.");
    }
    return InMemoryFile::Create(item["text"].get<std::string>());
  } else if (item["type"] == "image" || item["type"] == "audio") {
    if (!item.contains("path") && !item.contains("blob")) {
      return absl::InvalidArgumentError(
          "Audio or image item must contain a path or blob.");
    }
    return LoadMediaBytes(item, file_path_access);
  } else if (item["type"] == "tool_response") {
    return nullptr;
  }
  return absl::UnimplementedError(absl::StrCat(
      "Unsupported item type: ", item["type"].get_ref<const std::string&>()));
}

ordered_json NormalizeContent(const ordered_json& content) {
  if (content.is_string()) {
    if (content.get<std::string>().empty()) {
      return ordered_json::array();
    }
    return ordered_json::array(
        {{{"type", "text"}, {"text", content.get<std::string>()}}});
  }
  if (content.is_object()) {
    return ordered_json::array({content});
  }
  return content;
}

ordered_json NormalizeMessageContent(const ordered_json& message) {
  if (!message.contains("content")) {
    return message;
  }
  ordered_json result = message;
  result["content"] = NormalizeContent(message["content"]);
  return result;
}

absl::StatusOr<ordered_json> ResponseTextToMessage(
    absl::string_view response_text, const std::optional<Preface>& preface,
    absl::string_view code_fence_start, absl::string_view code_fence_end,
    SyntaxType syntax_type, const ParserOptions& options) {
  ordered_json message = {{"role", "assistant"}};
  if (preface.has_value() && std::holds_alternative<JsonPreface>(*preface) &&
      !std::get<JsonPreface>(*preface).tools.empty()) {
    ParserOptions options_with_tools = options;
    if (options_with_tools.regex_options.has_value() &&
        options_with_tools.regex_options->tools.empty()) {
      options_with_tools.regex_options->tools =
          std::get<JsonPreface>(*preface).tools;
    }
    ABSL_ASSIGN_OR_RETURN(
        ordered_json content_and_tool_calls,
        ParseTextAndToolCalls(response_text, code_fence_start, code_fence_end,
                              syntax_type, options_with_tools));
    if (content_and_tool_calls.contains("content")) {
      message["content"] = content_and_tool_calls["content"];
    }
    if (content_and_tool_calls.contains("tool_calls")) {
      message["tool_calls"] = content_and_tool_calls["tool_calls"];
    }
  } else {
    message["content"] = ordered_json::array(
        {{{"type", "text"}, {"text", std::string(response_text)}}});
  }
  return message;
}

absl::StatusOr<ordered_json> FormatToolCalls(
    const ordered_json& tool_calls,
    absl::FunctionRef<absl::StatusOr<std::string>(const ordered_json&)>
        format_value) {
  if (!tool_calls.is_array()) {
    return absl::InvalidArgumentError("Tool calls must be an array.");
  }
  ordered_json formatted_tool_calls = ordered_json::array();
  for (const auto& tool_call : tool_calls) {
    if (!tool_call.is_object() || !tool_call.contains("function")) {
      continue;
    }
    const ordered_json& function = tool_call["function"];
    if (!function.is_object() || !function.contains("name")) {
      continue;
    }
    ordered_json tool_call_input = ordered_json::object();
    tool_call_input["type"] = "function";
    tool_call_input["function"]["name"] = function["name"];

    if (function.contains("arguments")) {
      if (function["arguments"].is_object()) {
        for (const auto& [key, value] : function["arguments"].items()) {
          ABSL_ASSIGN_OR_RETURN(std::string formatted_value,
                                format_value(value));
          tool_call_input["function"]["arguments"][key] = formatted_value;
        }
      } else {
        tool_call_input["function"]["arguments"] = function["arguments"];
      }
    }

    formatted_tool_calls.push_back(tool_call_input);
  }
  return formatted_tool_calls;
}

absl::StatusOr<ordered_json> FormatToolsArray(
    const ordered_json& tools,
    absl::FunctionRef<absl::StatusOr<std::string>(const ordered_json&)>
        format_tool) {
  if (!tools.is_array()) {
    return absl::InvalidArgumentError("Tools must be an array.");
  }
  ordered_json formatted_tools = ordered_json::array();
  for (const auto& tool : tools) {
    ABSL_ASSIGN_OR_RETURN(std::string formatted_tool, format_tool(tool));
    formatted_tools.push_back(formatted_tool);
  }
  return formatted_tools;
}

}  // namespace litert::lm
