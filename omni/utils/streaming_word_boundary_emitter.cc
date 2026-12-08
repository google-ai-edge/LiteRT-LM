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

#include "omni/utils/streaming_word_boundary_emitter.h"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/string_view.h"  // from @com_google_absl
#include "omni/utils/text_utils.h"

namespace litert::omni {
namespace {

bool IsAsciiWhitespace(char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

bool IsCjkSentenceEnd(char32_t cp) {
  return cp == U'\u3002' || cp == U'\uFF01' || cp == U'\uFF1F' ||
         cp == U'\uFF61';  // 。！？｡
}

}  // namespace

void StreamingWordBoundaryEmitter::Append(absl::string_view text) {
  buffer_.append(text);
}

std::vector<std::string> StreamingWordBoundaryEmitter::PopReadyWords(
    bool flush_remainder) {
  std::vector<std::string> emitted;
  size_t word_start = 0;
  size_t cursor = 0;
  while (cursor < buffer_.size()) {
    const size_t cp_start = cursor;
    const char32_t cp = DecodeUtf8CodePoint(buffer_, cursor);
    if (cp < 0x80 && IsAsciiWhitespace(static_cast<char>(cp))) {
      if (cp_start > word_start) {
        emitted.push_back(buffer_.substr(word_start, cp_start - word_start));
      }
      word_start = cursor;
    } else if (IsCjkSentenceEnd(cp)) {
      emitted.push_back(buffer_.substr(word_start, cursor - word_start));
      word_start = cursor;
    }
  }
  buffer_.erase(0, word_start);
  if (flush_remainder && !buffer_.empty()) {
    emitted.push_back(std::move(buffer_));
    buffer_.clear();
  }
  return emitted;
}

}  // namespace litert::omni
