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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace litert::omni {
namespace {

using ::testing::ElementsAre;
using ::testing::IsEmpty;

TEST(StreamingWordBoundaryEmitterTest, StreamsAndFlushesCleanly) {
  StreamingWordBoundaryEmitter emitter;
  EXPECT_TRUE(emitter.empty());
  EXPECT_THAT(emitter.PopReadyWords(), IsEmpty());

  emitter.Append("  Hel");
  EXPECT_FALSE(emitter.empty());
  EXPECT_THAT(emitter.PopReadyWords(), IsEmpty());

  emitter.Append("lo\tworld!\r\n你");
  EXPECT_THAT(emitter.PopReadyWords(), ElementsAre("Hello", "world!"));

  emitter.Append("好。  （LiteRT，演示）");
  EXPECT_THAT(emitter.PopReadyWords(), ElementsAre("你好。"));

  EXPECT_THAT(emitter.PopReadyWords(/*flush_remainder=*/true),
              ElementsAre("（LiteRT，演示）"));
  EXPECT_TRUE(emitter.empty());
}

TEST(StreamingWordBoundaryEmitterTest, HandlesAllCjkSentenceEndPunctuation) {
  StreamingWordBoundaryEmitter emitter;
  emitter.Append("第一句！第二句？第三句｡末尾");
  EXPECT_THAT(emitter.PopReadyWords(),
              ElementsAre("第一句！", "第二句？", "第三句｡"));
  EXPECT_THAT(emitter.PopReadyWords(/*flush_remainder=*/true),
              ElementsAre("末尾"));
  EXPECT_TRUE(emitter.empty());
}

TEST(StreamingWordBoundaryEmitterTest, HandlesWhitespaceOnlyAndReset) {
  StreamingWordBoundaryEmitter emitter;
  emitter.Append(" \t\r\n ");
  EXPECT_THAT(emitter.PopReadyWords(/*flush_remainder=*/false), IsEmpty());
  EXPECT_TRUE(emitter.empty());

  emitter.Append(" \t\r\n ");
  EXPECT_THAT(emitter.PopReadyWords(/*flush_remainder=*/true), IsEmpty());
  EXPECT_TRUE(emitter.empty());

  emitter.Append("pending");
  EXPECT_FALSE(emitter.empty());
  emitter.Reset();
  EXPECT_TRUE(emitter.empty());
  EXPECT_THAT(emitter.PopReadyWords(/*flush_remainder=*/true), IsEmpty());
}

TEST(StreamingWordBoundaryEmitterTest, HandlesSplitUtf8AndNonAsciiCharacters) {
  StreamingWordBoundaryEmitter emitter;
  // Split 3-byte UTF-8 "。" (\xE3\x80\x82) across chunks.
  emitter.Append("你好\xE3\x80");
  EXPECT_THAT(emitter.PopReadyWords(), IsEmpty());
  EXPECT_FALSE(emitter.empty());

  emitter.Append("\x82  世界");
  EXPECT_THAT(emitter.PopReadyWords(), ElementsAre("你好。"));
  EXPECT_FALSE(emitter.empty());

  // Non-ASCII code point U+0120 (\xC4\xA0) has low byte 0x20 (' '), which must
  // not be mistaken for ASCII whitespace.
  emitter.Append(
      "\xC4\xA0"
      "next ");
  EXPECT_THAT(emitter.PopReadyWords(), ElementsAre("世界\xC4\xA0"
                                                   "next"));
  EXPECT_TRUE(emitter.empty());
}

}  // namespace
}  // namespace litert::omni
