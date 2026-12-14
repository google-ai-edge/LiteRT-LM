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

#include "support/preprocessor/stb_resize.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl

namespace litert::support {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;

// Returns `width * height * channels` bytes of a gradient image.
std::vector<uint8_t> Gradient(int width, int height, int channels) {
  std::vector<uint8_t> pixels(static_cast<size_t>(width) * height * channels);
  for (size_t i = 0; i < pixels.size(); ++i) {
    pixels[i] = static_cast<uint8_t>(i % 251);
  }
  return pixels;
}

class StbResizeTest : public ::testing::TestWithParam<int> {};

// Shrinking a screenshot-sized image used to hit the trapping alignment
// sanitizer in default (fastbuild) builds and kill the process with SIGILL.
TEST_P(StbResizeTest, DownscalesScreenshotSizedImage) {
  const int channels = GetParam();
  const std::vector<uint8_t> input = Gradient(1440, 900, channels);
  std::vector<uint8_t> output(static_cast<size_t>(480) * 288 * channels);

  EXPECT_THAT(ResizeSrgbUint8(input.data(), 1440, 900, output.data(), 480, 288,
                              channels),
              IsOk());
}

TEST_P(StbResizeTest, UpscalesSmallImage) {
  const int channels = GetParam();
  const std::vector<uint8_t> input = Gradient(40, 40, channels);
  std::vector<uint8_t> output(static_cast<size_t>(384) * 384 * channels);

  EXPECT_THAT(
      ResizeSrgbUint8(input.data(), 40, 40, output.data(), 384, 384, channels),
      IsOk());
}

INSTANTIATE_TEST_SUITE_P(Channels, StbResizeTest, ::testing::Values(1, 3, 4));

TEST(StbResizeErrorTest, RejectsUnsupportedChannelCount) {
  const std::vector<uint8_t> input = Gradient(4, 4, 5);
  std::vector<uint8_t> output(2 * 2 * 5);

  EXPECT_THAT(ResizeSrgbUint8(input.data(), 4, 4, output.data(), 2, 2, 5),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::support
