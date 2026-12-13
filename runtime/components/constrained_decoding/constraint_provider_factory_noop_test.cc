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

#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "runtime/components/constrained_decoding/constraint_provider_config.h"
#include "runtime/components/constrained_decoding/constraint_provider_factory.h"
#include "runtime/components/constrained_decoding/external_constraint_config.h"
#include "runtime/components/constrained_decoding/llg_constraint_config.h"
#include "runtime/components/constrained_decoding/llg_constraint_provider.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep
#include "support/tokenizer/tokenizer.h"

namespace litert::lm {

using Tokenizer = ::litert::support::Tokenizer;
using TokenizerType = ::litert::support::TokenizerType;
using TokenIds = ::litert::support::TokenIds;

namespace {

using ::testing::status::StatusIs;

class MockTokenizer : public Tokenizer {
 public:
  MOCK_METHOD(TokenizerType, GetTokenizerType, (), (const, override));
  MOCK_METHOD(absl::StatusOr<TokenIds>, TextToTokenIds, (absl::string_view),
              (const, override));
  MOCK_METHOD(absl::StatusOr<int>, TokenToId, (absl::string_view), (override));
  MOCK_METHOD(absl::StatusOr<std::string>, TokenIdsToText,
              (absl::Span<const int>, bool), (override));
  MOCK_METHOD(std::vector<std::string>, GetTokens, (), (const, override));
  MOCK_METHOD(int, GetVocabSize, (), (const, override));
};

TEST(ConstraintProviderNoopTest, LlgConstraintProviderNoopReturnsError) {
  MockTokenizer tokenizer;
  LlGuidanceConfig config;
  config.eos_ids = {1};
  EXPECT_THAT(LlgConstraintProvider::Create(tokenizer, config),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(ConstraintProviderNoopTest,
     CreateLlgToolCallConstraintProviderNoopReturnsError) {
  MockTokenizer tokenizer;
  EXPECT_THAT(CreateLlgToolCallConstraintProvider(
                  &tokenizer, /*stop_token_ids=*/{{1}},
                  /*fallback_eos_token=*/"<eos>", /*special_tokens=*/{}),
              StatusIs(absl::StatusCode::kUnimplemented));
}

TEST(ConstraintProviderNoopTest, CreateConstraintProviderNoopReturnsError) {
  MockTokenizer tokenizer;
  EXPECT_THAT(
      CreateConstraintProvider(ExternalConstraintConfig{}, tokenizer, {}),
      StatusIs(absl::StatusCode::kUnimplemented));
}

}  // namespace
}  // namespace litert::lm
