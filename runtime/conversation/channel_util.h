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

#ifndef THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_CHANNEL_UTIL_H_
#define THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_CHANNEL_UTIL_H_

#include <optional>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/conversation/io_types.h"
#include "runtime/engine/io_types.h"

namespace litert::lm {

inline constexpr absl::string_view kThoughtChannelName = "thought";
inline constexpr absl::string_view kReasoningContentKey = "reasoning_content";

// Extracts channel content from responses and removes it from the responses
// in-place. Returns a map from channel name to extracted content.
// Args:
//   channels: The list of channels to extract.
//   responses: The responses to extract channel content from.
//   open_channel_name: The name of the open channel, if any.
//     Open channels are usually due to a channel being started in the prefill
//     text.
// Returns:
//   A map from channel name to extracted content.
absl::StatusOr<absl::flat_hash_map<std::string, std::string>>
ExtractChannelContent(
    const std::vector<Channel>& channels, Responses& responses,
    const std::optional<std::string>& open_channel_name = std::nullopt);

// Returns true if the channel is considered a reasoning channel, either
// explicitly via `is_reasoning_channel` or implicitly if its name is "thought".
bool IsReasoningChannel(const Channel& channel);

// Returns true if the channel_name is "thought" or if it matches a configured
// Channel with is_reasoning_channel set to true.
bool IsReasoningChannel(absl::string_view channel_name,
                        const std::vector<Channel>& channels = {});

// Inserts extracted channel content into the assistant message under the
// "channels" key. If a channel is a reasoning channel (e.g. "thought" or marked
// with is_reasoning_channel = true), it is also copied to a top-level Message
// field called "reasoning_content".
void InsertChannelContentIntoMessage(
    const absl::flat_hash_map<std::string, std::string>& channel_content,
    Message& assistant_message, const std::vector<Channel>& channels);

// Detects if there is an open channel at the end of the text.
// A channel is open if the start tag is present but the end tag is not.
// If multiple channels are open, the one with the most recent start tag is
// returned.
std::optional<std::string> GetOpenChannelName(
    absl::string_view text, const std::vector<Channel>& channels);

// If `channel.start` ends with '\n' and `channel.end` starts with '\n' (with
// `channel.end.size() > 1`), returns `channel.end` without its leading '\n'
// (e.g. "</think>" for start="<think>\n", end="\n</think>"). This allows an
// empty channel body with a single shared newline (e.g. "<think>\n</think>")
// to close immediately after `channel.start`. Otherwise returns an empty view.
// The returned view points into `channel.end` and must not outlive `channel`.
absl::string_view GetEmptyBodyChannelEnd(const Channel& channel);

// Result of stripping trailing closed channel blocks from a generation prompt.
// Both views point into the input text passed to
// `StripTrailingClosedChannels` and must not outlive it.
struct StrippedClosedChannels {
  // The text remaining before the stripped trailing closed channel block(s).
  absl::string_view prefix;
  // Trailing ASCII whitespace that appeared after the last stripped closed
  // channel block (e.g. "\n\n" in
  // "<|im_start|>assistant\n<think>\n\n</think>\n\n").
  absl::string_view trailing_whitespace;
};

// Strips one or more consecutive closed channel blocks from the end of `text`,
// ignoring ASCII whitespace after the final block and between stripped blocks.
// Channels with an empty `channel_name`, `start`, or `end` are ignored.
// Returns `std::nullopt` if `text` does not end with a closed channel block.
std::optional<StrippedClosedChannels> StripTrailingClosedChannels(
    absl::string_view text, const std::vector<Channel>& channels);

// Recovers assistant refill text when `new_string` does not start with
// `old_string` because `old_string` ended with a generation prompt containing
// closed channel block(s) (e.g. Gemma 4's `<|channel>thought\n<channel|>` or
// Qwen's `<think>\n\n</think>\n\n`) that the template omitted when re-rendering
// the completed assistant turn in `new_string`.
//
// `old_base_string` is the prompt rendered for the same `old_messages` with
// `add_generation_prompt = false`. Returns the remaining assistant suffix to
// prefill after the closed channel block already in the KV cache, or
// `std::nullopt` if recovery does not apply (including when `new_string`
// preserves a configured channel block at the start of the assistant turn).
std::optional<std::string> TryGetRefillTextAfterClosedChannelPrompt(
    absl::string_view old_string, absl::string_view old_base_string,
    absl::string_view new_string, const std::vector<Channel>& channels);

}  // namespace litert::lm

#endif  // THIRD_PARTY_ODML_LITERT_LM_RUNTIME_CONVERSATION_CHANNEL_UTIL_H_
