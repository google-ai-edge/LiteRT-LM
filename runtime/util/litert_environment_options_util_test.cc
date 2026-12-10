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

#include "runtime/util/litert_environment_options_util.h"

#include <array>
#include <cstdint>

#include <gtest/gtest.h>
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_any.h"  // from @litert
#include "litert/cc/litert_api_types.h"  // from @litert
#include "litert/cc/litert_environment_options.h"  // from @litert

namespace litert::lm {
namespace {

using ::litert::EnvironmentOptions;
using ::litert::LiteRtVariant;
using ::litert::StringView;

TEST(LiteRtEnvironmentOptionsUtilTest, ReturnsEmptyWhenNotSet) {
  EnvironmentOptions options({});
  EXPECT_EQ(GetRuntimeLibraryDir(options), "");
}

TEST(LiteRtEnvironmentOptionsUtilTest, ReturnsCStringValue) {
  const std::array<EnvironmentOptions::Option, 1> opts = {
      EnvironmentOptions::Option(EnvironmentOptions::Tag::kRuntimeLibraryDir,
                                 LiteRtVariant("/path/to/runtime/libs")),
  };
  EnvironmentOptions options(absl::MakeConstSpan(opts));
  EXPECT_EQ(GetRuntimeLibraryDir(options), "/path/to/runtime/libs");
}

TEST(LiteRtEnvironmentOptionsUtilTest, ReturnsStringViewValue) {
  const std::array<EnvironmentOptions::Option, 1> opts = {
      EnvironmentOptions::Option(
          EnvironmentOptions::Tag::kRuntimeLibraryDir,
          LiteRtVariant(StringView("/another/lib/dir"))),
  };
  EnvironmentOptions options(absl::MakeConstSpan(opts));
  EXPECT_EQ(GetRuntimeLibraryDir(options), "/another/lib/dir");
}

TEST(LiteRtEnvironmentOptionsUtilTest, ReturnsEmptyForNonStringOption) {
  const std::array<EnvironmentOptions::Option, 1> opts = {
      EnvironmentOptions::Option(EnvironmentOptions::Tag::kRuntimeLibraryDir,
                                 LiteRtVariant(int64_t{42})),
  };
  EnvironmentOptions options(absl::MakeConstSpan(opts));
  EXPECT_EQ(GetRuntimeLibraryDir(options), "");
}

}  // namespace
}  // namespace litert::lm
