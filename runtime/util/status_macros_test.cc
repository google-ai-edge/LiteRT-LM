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

#include "runtime/util/status_macros.h"

#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl

namespace litert::lm {
namespace {

using ::testing::HasSubstr;

TEST(StatusMacrosTest, ContextLimitReachedErrorCarriesPayloadAndPreservesText) {
  const absl::Status status =
      ContextLimitReachedError("Not enough space left in the context window.");
  EXPECT_EQ(status.code(), absl::StatusCode::kResourceExhausted);
  EXPECT_THAT(status.message(), HasSubstr("Not enough space left"));
  EXPECT_TRUE(IsContextLimitReachedError(status));
  EXPECT_FALSE(IsDependentTaskFailedError(status));

  // Copying and moving through StatusOr preserves the payload.
  absl::StatusOr<int> status_or = status;
  EXPECT_TRUE(IsContextLimitReachedError(status_or.status()));
  absl::Status moved = std::move(status_or).status();
  EXPECT_TRUE(IsContextLimitReachedError(moved));
}

TEST(StatusMacrosTest, NonContextResourceExhaustedIsNotContextLimitError) {
  const absl::Status oom_status =
      absl::ResourceExhaustedError("OpenCL buffer allocation out of memory.");
  EXPECT_FALSE(IsContextLimitReachedError(oom_status));
  EXPECT_FALSE(IsContextLimitReachedError(absl::OkStatus()));
  EXPECT_FALSE(
      IsContextLimitReachedError(absl::InvalidArgumentError("bad input")));
}

TEST(StatusMacrosTest, DependentTaskFailedErrorCarriesPayloadAndPreservesText) {
  const absl::Status status =
      DependentTaskFailedError("Task failed with state: 7");
  EXPECT_EQ(status.code(), absl::StatusCode::kInternal);
  EXPECT_THAT(status.message(), HasSubstr("Task failed with state: 7"));
  EXPECT_TRUE(IsDependentTaskFailedError(status));
  EXPECT_FALSE(IsContextLimitReachedError(status));

  // Plain INTERNAL errors are not treated as dependent-task skips.
  EXPECT_FALSE(
      IsDependentTaskFailedError(absl::InternalError("Unexpected null ptr")));
  EXPECT_FALSE(IsDependentTaskFailedError(absl::OkStatus()));
}

}  // namespace
}  // namespace litert::lm
