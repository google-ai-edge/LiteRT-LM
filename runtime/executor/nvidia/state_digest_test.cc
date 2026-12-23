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

#include "runtime/executor/nvidia/state_digest.h"

#include <cstdint>
#include <string>

#include <gtest/gtest.h>

namespace litert::lm::nvidia {
namespace {

uint64_t DigestOf(const std::string& bytes) {
  Fnv1a64 digest;
  digest.UpdateBytes(bytes.data(), bytes.size());
  return digest.value();
}

TEST(StateDigestTest, KnownVectorsOfFnv1a64) {
  EXPECT_EQ(Fnv1a64().value(), 0xcbf29ce484222325ULL);
  EXPECT_EQ(DigestOf(""), 0xcbf29ce484222325ULL);
  EXPECT_EQ(DigestOf("a"), 0xaf63dc4c8601ec8cULL);
  EXPECT_EQ(DigestOf("foobar"), 0x85944171f73967e8ULL);
}

TEST(StateDigestTest, UpdatesAddUp) {
  Fnv1a64 in_parts;
  in_parts.UpdateBytes("foo", 3);
  in_parts.UpdateBytes(nullptr, 0);
  in_parts.UpdateBytes("bar", 3);
  EXPECT_EQ(in_parts.value(), DigestOf("foobar"));
}

TEST(StateDigestTest, AnInt32IsItsFourBytesLeastSignificantFirst) {
  Fnv1a64 as_int;
  as_int.UpdateInt32(0x04030201);
  EXPECT_EQ(as_int.value(), DigestOf("\x01\x02\x03\x04"));

  Fnv1a64 negative;
  negative.UpdateInt32(-2);
  EXPECT_EQ(negative.value(), DigestOf("\xfe\xff\xff\xff"));

  Fnv1a64 zero;
  zero.UpdateInt32(0);
  EXPECT_EQ(zero.value(), DigestOf(std::string(4, '\0')));
  EXPECT_NE(zero.value(), Fnv1a64().value());
}

TEST(StateDigestTest, FormatsSixteenLowercaseHexDigits) {
  EXPECT_EQ(FormatHex64(0), "0000000000000000");
  EXPECT_EQ(FormatHex64(0x1), "0000000000000001");
  EXPECT_EQ(FormatHex64(0xcbf29ce484222325ULL), "cbf29ce484222325");
  EXPECT_EQ(FormatHex64(0xAF63DC4C8601EC8CULL), "af63dc4c8601ec8c");
  EXPECT_EQ(FormatHex64(~uint64_t{0}), "ffffffffffffffff");
}

}  // namespace
}  // namespace litert::lm::nvidia
