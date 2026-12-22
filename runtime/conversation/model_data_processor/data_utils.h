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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_DATA_UTILS_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_DATA_UTILS_H_

#include <memory>
#include <optional>
#include <string>

#include "absl/functional/function_ref.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "nlohmann/json_fwd.hpp"  // from @nlohmann_json
#include "runtime/components/tool_use/parser_utils.h"
#include "runtime/conversation/io_types.h"
#include "runtime/util/memory_mapped_file.h"

namespace litert::lm {

// Controls whether `LoadItemData()` and `LoadMediaBytes()` may read local
// files specified via `"path"`.
enum class FilePathAccess {
  kDisabled,
  kAllowed,
};

// Loads the item data from the given JSON object to a MemoryMappedFile.
// The expected item content is:
// 1. Text item
//  {
//    "type": "text",
//    "text": "some text"
//  }
//
// 2. Image item
//  {
//    "type": "image",
//    "path": "/file/path/to/image",
//  }
//  {
//    "type": "image",
//    "blob": "base64 encoded image bytes as string (or binary JSON value)",
//  }
//
// 3. Audio item
//  {
//    "type": "audio",
//    "path": "/file/path/to/audio",
//  }
//  {
//    "type": "audio",
//    "blob": "base64 encoded audio bytes as string (or binary JSON value)",
//  }
//
// Note: though we support loading image and audio data from blob, this format
// is less efficient and less favorable. Loading from a filesystem `"path"` is
// disabled by default (`FilePathAccess::kDisabled`) to prevent arbitrary file
// reads from untrusted messages; only trusted callers should pass
// `FilePathAccess::kAllowed`.
//
// `"type": "video"` items are not loaded here: they hold a list of frames that
// model data processors with video support expand themselves (see
// `LoadMediaBytes()` for loading one frame).
absl::StatusOr<std::unique_ptr<MemoryMappedFile>> LoadItemData(
    const nlohmann::ordered_json& item,
    FilePathAccess file_path_access = FilePathAccess::kDisabled);

// Loads the media bytes of `item` from its `"path"` (memory mapped, when
// `file_path_access` is `FilePathAccess::kAllowed`) or `"blob"` (base64 string
// or binary JSON value).
//
// args:
//   item: JSON object with a `"path"` or `"blob"` field, e.g. an image or
//     audio content item, or one frame of a `"type": "video"` item.
//   file_path_access: Whether loading from `"path"` is permitted. Disabled by
//     default so untrusted JSON messages cannot read arbitrary local files.
// returns:
//   The loaded bytes, or an InvalidArgumentError if neither field is present,
//   `"path"` is provided when `file_path_access` is
//   `FilePathAccess::kDisabled`, or the blob is not valid base64.
absl::StatusOr<std::unique_ptr<MemoryMappedFile>> LoadMediaBytes(
    const nlohmann::ordered_json& item,
    FilePathAccess file_path_access = FilePathAccess::kDisabled);

// Normalizes a message's "content" value into a list of multimodal parts.
// - If "content" is a string, wraps it into [{"type": "text", "text": string}].
// - If "content" is an object, wraps it into [object].
// - If "content" is already an array, preserves it.
nlohmann::ordered_json NormalizeContent(const nlohmann::ordered_json& content);

// Normalizes the "content" field of a message into a list of multimodal parts.
// - If "content" is a string, wraps it into [{"type": "text", "text": string}].
// - If "content" is an object, wraps it into [object].
// - If "content" is already an array, preserves it.
// - If "content" is absent (e.g. assistant tool calls), returns message
// unchanged.
nlohmann::ordered_json NormalizeMessageContent(
    const nlohmann::ordered_json& message);

// Converts a raw model response text into an assistant Message JSON object.
// If `preface` contains non-empty tools, parses text and tool calls using the
// provided syntax and parser options; otherwise, wraps the response text into a
// standard text content array.
absl::StatusOr<nlohmann::ordered_json> ResponseTextToMessage(
    absl::string_view response_text, const std::optional<Preface>& preface,
    absl::string_view code_fence_start, absl::string_view code_fence_end,
    SyntaxType syntax_type, const ParserOptions& options);

// Validates that `tool_calls` is a JSON array and formats each tool call by
// applying `format_value` to each argument value in each function call object.
absl::StatusOr<nlohmann::ordered_json> FormatToolCalls(
    const nlohmann::ordered_json& tool_calls,
    absl::FunctionRef<
        absl::StatusOr<std::string>(const nlohmann::ordered_json&)>
        format_value);

// Validates that `tools` is a JSON array and formats each tool entry using
// `format_tool`.
absl::StatusOr<nlohmann::ordered_json> FormatToolsArray(
    const nlohmann::ordered_json& tools,
    absl::FunctionRef<
        absl::StatusOr<std::string>(const nlohmann::ordered_json&)>
        format_tool);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_MODEL_DATA_PROCESSOR_DATA_UTILS_H_
