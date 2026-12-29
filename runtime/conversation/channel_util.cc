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

#include "runtime/conversation/channel_util.h"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/match.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/conversation/io_types.h"
#include "runtime/engine/io_types.h"
#include "re2/re2.h"  // from @com_googlesource_code_re2

namespace litert::lm {

namespace {
constexpr absl::string_view kChannelsKey = "channels";
}  // namespace

absl::StatusOr<absl::flat_hash_map<std::string, std::string>>
ExtractChannelContent(const std::vector<Channel>& channels,
                      Responses& responses,
                      const std::optional<std::string>& open_channel_name) {
  absl::flat_hash_map<std::string, std::string> extracted_fields;
  if (responses.GetTexts().empty()) {
    return extracted_fields;
  }

  if (responses.GetTexts().size() > 1) {
    return absl::InvalidArgumentError(
        "When extracting channel text, responses must not have more than one "
        "text element.");
  }

  if (!responses.GetTexts().empty()) {
    std::string content = responses.GetTexts()[0];
    for (const auto& channel : channels) {
      std::string escaped_start = RE2::QuoteMeta(channel.start);
      std::string escaped_end = RE2::QuoteMeta(channel.end);
      absl::string_view empty_body_end = GetEmptyBodyChannelEnd(channel);
      std::string body_pattern =
          empty_body_end.empty()
              ? "(.*?)(" + escaped_end + "|$)"
              : "(?:" + RE2::QuoteMeta(empty_body_end) + "|(.*?)(" +
                    escaped_end + "|$))";
      RE2 re("(?s)(.*?)" + escaped_start + body_pattern);

      std::string channel_content;
      std::string new_content;
      absl::string_view remaining_content(content);
      std::string text_before;
      std::string text_inside;
      std::string end_match;

      bool matched = false;
      if (open_channel_name.has_value() &&
          *open_channel_name == channel.channel_name) {
        RE2 first_re("(?s)" + body_pattern);
        if (RE2::Consume(&remaining_content, first_re, &text_inside,
                         &end_match)) {
          channel_content += text_inside;
          matched = true;
        }
      }

      while (RE2::Consume(&remaining_content, re, &text_before, &text_inside,
                          &end_match)) {
        new_content += text_before;
        channel_content += text_inside;
        matched = true;
      }
      new_content += std::string(remaining_content);

      if (matched) {
        content = new_content;
        extracted_fields[channel.channel_name] += channel_content;
      }
    }
    responses.GetMutableTexts()[0] = content;
  }
  return extracted_fields;
}

bool IsReasoningChannel(const Channel& channel) {
  return channel.is_reasoning_channel ||
         channel.channel_name == kThoughtChannelName;
}

bool IsReasoningChannel(absl::string_view channel_name,
                        const std::vector<Channel>& channels) {
  if (channel_name == kThoughtChannelName) {
    return true;
  }
  for (const auto& channel : channels) {
    if (channel.channel_name == channel_name) {
      return channel.is_reasoning_channel;
    }
  }
  return false;
}

void InsertChannelContentIntoMessage(
    const absl::flat_hash_map<std::string, std::string>& channel_content,
    Message& assistant_message, const std::vector<Channel>& channels) {
  // Insert channel content into the message.
  for (const auto& [channel_name, value] : channel_content) {
    assistant_message[std::string(kChannelsKey)][channel_name] = value;
  }

  // Collect content from all reasoning channels.
  std::vector<std::string> reasoning_contents;
  for (const auto& channel : channels) {
    if (IsReasoningChannel(channel)) {
      auto it = channel_content.find(channel.channel_name);
      if (it != channel_content.end()) {
        reasoning_contents.push_back(it->second);
      }
    }
  }

  // Insert reasoning content into the message.
  // If there are multiple reasoning channels, their contents are concatenated.
  if (!reasoning_contents.empty()) {
    assistant_message[std::string(kReasoningContentKey)] =
        absl::StrJoin(reasoning_contents, "\n");
  }
}

std::optional<std::string> GetOpenChannelName(
    absl::string_view text, const std::vector<Channel>& channels) {
  std::optional<std::string> open_channel_name;
  size_t max_start_pos = std::string::npos;

  for (const auto& channel : channels) {
    if (channel.start.empty()) {
      continue;
    }

    size_t last_start = text.rfind(channel.start);
    if (last_start == absl::string_view::npos) {
      continue;
    }

    size_t last_end =
        channel.end.empty() ? absl::string_view::npos : text.rfind(channel.end);

    bool is_open =
        (last_end == absl::string_view::npos) || (last_start > last_end);

    if (is_open) {
      if (max_start_pos == std::string::npos || last_start > max_start_pos) {
        max_start_pos = last_start;
        open_channel_name = channel.channel_name;
      }
    }
  }

  return open_channel_name;
}

absl::string_view GetEmptyBodyChannelEnd(const Channel& channel) {
  if (!channel.start.empty() && channel.start.back() == '\n' &&
      channel.end.size() > 1 && channel.end.front() == '\n') {
    return absl::string_view(channel.end).substr(1);
  }
  return {};
}

std::optional<StrippedClosedChannels> StripTrailingClosedChannels(
    absl::string_view text, const std::vector<Channel>& channels) {
  absl::string_view remaining = text;
  absl::string_view trailing_whitespace;
  bool stripped_any = false;

  while (true) {
    size_t best_start = absl::string_view::npos;
    size_t best_end = absl::string_view::npos;
    size_t best_start_len = 0;

    for (const auto& channel : channels) {
      if (channel.channel_name.empty() || channel.start.empty() ||
          channel.end.empty()) {
        continue;
      }

      // Scan left-to-right matching `ExtractChannelContent` semantics so
      // overlapping/identical delimiters and whitespace-only end delimiters are
      // parsed consistently.
      absl::string_view empty_body_end = GetEmptyBodyChannelEnd(channel);
      size_t pos = 0;
      size_t last_start = absl::string_view::npos;
      size_t last_end = absl::string_view::npos;
      while (pos < remaining.size()) {
        size_t start = remaining.find(channel.start, pos);
        if (start == absl::string_view::npos) {
          break;
        }
        size_t body_start = start + channel.start.size();
        if (!empty_body_end.empty() &&
            absl::StartsWith(remaining.substr(body_start), empty_body_end)) {
          last_start = start;
          last_end = body_start + empty_body_end.size();
          pos = last_end;
          continue;
        }
        size_t end = remaining.find(channel.end, body_start);
        if (end == absl::string_view::npos) {
          // An unclosed start tag leaves this channel open at the end.
          last_start = absl::string_view::npos;
          break;
        }
        last_start = start;
        last_end = end + channel.end.size();
        pos = last_end;
      }

      if (last_start != absl::string_view::npos &&
          absl::StripLeadingAsciiWhitespace(remaining.substr(last_end))
              .empty()) {
        // Select the rightmost trailing closed channel (breaking ties by
        // longest start delimiter) so shared end delimiters do not let an
        // earlier unclosed channel swallow a later closed channel.
        if (best_start == absl::string_view::npos || last_start > best_start ||
            (last_start == best_start &&
             channel.start.size() > best_start_len)) {
          best_start = last_start;
          best_end = last_end;
          best_start_len = channel.start.size();
        }
      }
    }

    if (best_start == absl::string_view::npos) {
      break;
    }

    if (!stripped_any) {
      trailing_whitespace = remaining.substr(best_end);
    }
    remaining = remaining.substr(0, best_start);
    stripped_any = true;
  }

  if (!stripped_any) {
    return std::nullopt;
  }
  return StrippedClosedChannels{
      .prefix = remaining,
      .trailing_whitespace = trailing_whitespace,
  };
}

std::optional<std::string> TryGetRefillTextAfterClosedChannelPrompt(
    absl::string_view old_string, absl::string_view old_base_string,
    absl::string_view new_string, const std::vector<Channel>& channels) {
  if (!absl::StartsWith(old_string, old_base_string) ||
      !absl::StartsWith(new_string, old_base_string)) {
    return std::nullopt;
  }

  absl::string_view gen_prompt = old_string.substr(old_base_string.size());
  auto stripped = StripTrailingClosedChannels(gen_prompt, channels);
  if (!stripped.has_value()) {
    return std::nullopt;
  }

  absl::string_view new_suffix = new_string.substr(old_base_string.size());
  if (!absl::StartsWith(new_suffix, stripped->prefix)) {
    return std::nullopt;
  }

  absl::string_view refill_text = new_suffix.substr(stripped->prefix.size());
  // Stripping `trailing_whitespace` is intentionally best-effort: when the
  // template emitted separator whitespace after a closed empty channel block on
  // `add_generation_prompt=true` (e.g., Qwen's `<think>\n\n</think>\n\n`),
  // stripping a matching prefix avoids duplicating that whitespace in the KV
  // cache, while still recovering if the re-rendered turn omitted the separator
  // whitespace rather than failing the turn.
  if (!stripped->trailing_whitespace.empty() &&
      absl::StartsWith(refill_text, stripped->trailing_whitespace)) {
    refill_text.remove_prefix(stripped->trailing_whitespace.size());
  }

  // Only recover when the template omitted the channel block from the
  // re-rendered assistant turn. If `refill_text` starts with a configured
  // channel block (e.g., a template re-rendering `reasoning_content` via
  // `preserve_thinking=true`), appending it after the closed channel already in
  // the KV cache would duplicate channel blocks, so return `std::nullopt`.
  absl::string_view trimmed_refill_text =
      absl::StripLeadingAsciiWhitespace(refill_text);
  for (const auto& channel : channels) {
    if (!channel.channel_name.empty() && !channel.start.empty() &&
        (absl::StartsWith(refill_text, channel.start) ||
         absl::StartsWith(trimmed_refill_text, channel.start))) {
      return std::nullopt;
    }
  }

  return std::string(refill_text);
}

}  // namespace litert::lm
