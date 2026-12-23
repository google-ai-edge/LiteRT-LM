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

#include "runtime/executor/nvidia/tensor_buffer_copier.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "litert/test/matchers.h"  // from @litert
#include "runtime/util/convert_tensor_buffer.h"
#include "runtime/util/test_utils.h"  // IWYU pragma: keep

namespace litert::lm::nvidia {
namespace {

using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::status::StatusIs;

constexpr size_t kFloat = sizeof(float);

// A host buffer [1, n] holding `values`.
template <typename T>
TensorBuffer MakeBuffer(const std::vector<T>& values) {
  auto buffer = CopyToTensorBuffer<T>(absl::MakeConstSpan(values),
                                      {1, static_cast<int>(values.size())});
  EXPECT_TRUE(buffer.HasValue());
  return std::move(*buffer);
}

template <typename T>
std::vector<T> Values(const TensorBuffer& buffer) {
  auto values = CopyFromTensorBuffer<T>(buffer);
  EXPECT_TRUE(values.HasValue());
  return values.HasValue() ? *values : std::vector<T>();
}

TEST(HostTensorBufferCopierTest, LocksBuffersOnTheHost) {
  EXPECT_FALSE(CreateHostTensorBufferCopier()->stays_on_device());
}

TEST(HostTensorBufferCopierTest, CopiesNothingForNoCopies) {
  EXPECT_OK(CreateHostTensorBufferCopier()->Copy({}));
}

TEST(HostTensorBufferCopierTest, CopiesAWholeBuffer) {
  TensorBuffer src = MakeBuffer<float>({1.0f, 2.0f, 3.0f, 4.0f});
  TensorBuffer dst = MakeBuffer<float>({-1.0f, -2.0f, -3.0f, -4.0f});
  const std::vector<TensorBufferRegionCopy> copies = {
      {.src = &src, .dst = &dst, .size = 4 * kFloat}};

  ASSERT_OK(CreateHostTensorBufferCopier()->Copy(copies));

  EXPECT_THAT(Values<float>(dst), ElementsAre(1.0f, 2.0f, 3.0f, 4.0f));
  EXPECT_THAT(Values<float>(src), ElementsAre(1.0f, 2.0f, 3.0f, 4.0f));
}

TEST(HostTensorBufferCopierTest, CopiesARegionAndKeepsTheRest) {
  TensorBuffer src = MakeBuffer<float>({1.0f, 2.0f, 3.0f, 4.0f});
  TensorBuffer dst = MakeBuffer<float>({-1.0f, -2.0f, -3.0f, -4.0f, -5.0f});
  // Elements [1, 3) of the source to elements [2, 4) of the destination.
  const std::vector<TensorBufferRegionCopy> copies = {{.src = &src,
                                                       .src_offset = 1 * kFloat,
                                                       .dst = &dst,
                                                       .dst_offset = 2 * kFloat,
                                                       .size = 2 * kFloat}};

  ASSERT_OK(CreateHostTensorBufferCopier()->Copy(copies));

  EXPECT_THAT(Values<float>(dst), ElementsAre(-1.0f, -2.0f, 2.0f, 3.0f, -5.0f));
}

TEST(HostTensorBufferCopierTest, CopiesTheLastBytesOfABuffer) {
  TensorBuffer src = MakeBuffer<float>({1.0f, 2.0f});
  TensorBuffer dst = MakeBuffer<float>({-1.0f, -2.0f, -3.0f});
  const std::vector<TensorBufferRegionCopy> copies = {{.src = &src,
                                                       .src_offset = 1 * kFloat,
                                                       .dst = &dst,
                                                       .dst_offset = 2 * kFloat,
                                                       .size = 1 * kFloat}};

  ASSERT_OK(CreateHostTensorBufferCopier()->Copy(copies));

  EXPECT_THAT(Values<float>(dst), ElementsAre(-1.0f, -2.0f, 2.0f));
}

TEST(HostTensorBufferCopierTest, AppliesTheCopiesInOrder) {
  TensorBuffer a = MakeBuffer<float>({1.0f, 2.0f});
  TensorBuffer b = MakeBuffer<float>({3.0f, 4.0f});
  TensorBuffer c = MakeBuffer<float>({5.0f, 6.0f});
  // c gets what a had, through b; then b's first element is overwritten again.
  const std::vector<TensorBufferRegionCopy> copies = {
      {.src = &a, .dst = &b, .size = 2 * kFloat},
      {.src = &b, .dst = &c, .size = 2 * kFloat},
      {.src = &a, .src_offset = 1 * kFloat, .dst = &b, .size = 1 * kFloat},
  };

  ASSERT_OK(CreateHostTensorBufferCopier()->Copy(copies));

  EXPECT_THAT(Values<float>(a), ElementsAre(1.0f, 2.0f));
  EXPECT_THAT(Values<float>(b), ElementsAre(2.0f, 2.0f));
  EXPECT_THAT(Values<float>(c), ElementsAre(1.0f, 2.0f));
}

TEST(HostTensorBufferCopierTest, TheLastCopyOfARangeWins) {
  TensorBuffer a = MakeBuffer<float>({1.0f, 2.0f});
  TensorBuffer b = MakeBuffer<float>({3.0f, 4.0f});
  TensorBuffer dst = MakeBuffer<float>({-1.0f, -2.0f});
  const std::vector<TensorBufferRegionCopy> copies = {
      {.src = &a, .dst = &dst, .size = 2 * kFloat},
      {.src = &b, .dst = &dst, .size = 1 * kFloat},
  };

  ASSERT_OK(CreateHostTensorBufferCopier()->Copy(copies));

  EXPECT_THAT(Values<float>(dst), ElementsAre(3.0f, 2.0f));
}

TEST(HostTensorBufferCopierTest, CopiesBetweenRangesOfOneBuffer) {
  TensorBuffer ring = MakeBuffer<float>({1.0f, 2.0f, 3.0f, 4.0f});
  // Element 3 to element 0, then the new element 0 to element 1.
  const std::vector<TensorBufferRegionCopy> copies = {
      {.src = &ring, .src_offset = 3 * kFloat, .dst = &ring, .size = kFloat},
      {.src = &ring, .dst = &ring, .dst_offset = 1 * kFloat, .size = kFloat},
  };

  ASSERT_OK(CreateHostTensorBufferCopier()->Copy(copies));

  EXPECT_THAT(Values<float>(ring), ElementsAre(4.0f, 4.0f, 3.0f, 4.0f));
}

TEST(HostTensorBufferCopierTest, TakesDuplicatesAsOneBuffer) {
  TensorBuffer buffer = MakeBuffer<float>({1.0f, 2.0f, 3.0f, 4.0f});
  LITERT_ASSERT_OK_AND_ASSIGN(TensorBuffer duplicate, buffer.Duplicate());
  TensorBuffer other = MakeBuffer<float>({5.0f, 6.0f});
  // The first half moves to the second half through the duplicate, which the
  // third copy then reads through the first object.
  const std::vector<TensorBufferRegionCopy> copies = {
      {.src = &buffer,
       .dst = &duplicate,
       .dst_offset = 2 * kFloat,
       .size = 2 * kFloat},
      {.src = &other, .dst = &duplicate, .size = 2 * kFloat},
      {.src = &buffer, .src_offset = 3 * kFloat, .dst = &other, .size = kFloat},
  };

  ASSERT_OK(CreateHostTensorBufferCopier()->Copy(copies));

  EXPECT_THAT(Values<float>(buffer), ElementsAre(5.0f, 6.0f, 1.0f, 2.0f));
  EXPECT_THAT(Values<float>(other), ElementsAre(2.0f, 6.0f));
}

TEST(HostTensorBufferCopierTest, CopiesSingleBytes) {
  TensorBuffer src = MakeBuffer<int8_t>({1, 2, 3});
  TensorBuffer dst = MakeBuffer<int8_t>({-1, -2, -3});
  const std::vector<TensorBufferRegionCopy> copies = {
      {.src = &src, .src_offset = 1, .dst = &dst, .dst_offset = 2, .size = 1}};

  ASSERT_OK(CreateHostTensorBufferCopier()->Copy(copies));

  EXPECT_THAT(Values<int8_t>(dst), ElementsAre(-1, -2, 2));
}

// The copies that `Copy()` rejects. Each test case has a valid first copy
// into `dst_`, which must not happen either.
class HostTensorBufferCopierInvalidTest : public ::testing::Test {
 protected:
  void ExpectRejected(TensorBufferRegionCopy invalid,
                      const char* message_part) {
    const std::vector<TensorBufferRegionCopy> copies = {
        {.src = &src_, .dst = &dst_, .size = 4 * kFloat}, invalid};
    EXPECT_THAT(
        CreateHostTensorBufferCopier()->Copy(copies),
        StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr(message_part)));
    EXPECT_THAT(Values<float>(dst_), ElementsAre(-1.0f, -2.0f, -3.0f, -4.0f));
    EXPECT_THAT(Values<float>(src_), ElementsAre(1.0f, 2.0f, 3.0f, 4.0f));
  }

  TensorBuffer src_ = MakeBuffer<float>({1.0f, 2.0f, 3.0f, 4.0f});
  TensorBuffer dst_ = MakeBuffer<float>({-1.0f, -2.0f, -3.0f, -4.0f});
};

TEST_F(HostTensorBufferCopierInvalidTest, NoSource) {
  ExpectRejected({.src = nullptr, .dst = &dst_, .size = kFloat},
                 "copy 1 has no source");
}

TEST_F(HostTensorBufferCopierInvalidTest, NoDestination) {
  ExpectRejected({.src = &src_, .dst = nullptr, .size = kFloat},
                 "copy 1 has no source or no destination");
}

TEST_F(HostTensorBufferCopierInvalidTest, SizeZero) {
  ExpectRejected({.src = &src_, .dst = &dst_, .size = 0}, "size 0");
}

TEST_F(HostTensorBufferCopierInvalidTest, SourceRangeEndsAfterTheBuffer) {
  ExpectRejected({.src = &src_,
                  .src_offset = 3 * kFloat,
                  .dst = &dst_,
                  .size = 2 * kFloat},
                 "of a source of 16 bytes");
}

TEST_F(HostTensorBufferCopierInvalidTest, DestinationRangeEndsAfterTheBuffer) {
  ExpectRejected({.src = &src_,
                  .dst = &dst_,
                  .dst_offset = 3 * kFloat,
                  .size = 2 * kFloat},
                 "of a destination of 16 bytes");
}

TEST_F(HostTensorBufferCopierInvalidTest, SizeLargerThanTheBuffers) {
  ExpectRejected({.src = &src_, .dst = &dst_, .size = 5 * kFloat},
                 "of a source of 16 bytes");
}

TEST_F(HostTensorBufferCopierInvalidTest, RangeThatOverflows) {
  // offset + size wraps around to a small number.
  ExpectRejected({.src = &src_,
                  .src_offset = std::numeric_limits<size_t>::max() - 3,
                  .dst = &dst_,
                  .size = 2 * kFloat},
                 "of a source of 16 bytes");
  ExpectRejected({.src = &src_,
                  .dst = &dst_,
                  .dst_offset = std::numeric_limits<size_t>::max() - 3,
                  .size = 2 * kFloat},
                 "of a destination of 16 bytes");
}

TEST_F(HostTensorBufferCopierInvalidTest, DifferentElementTypes) {
  TensorBuffer ints = MakeBuffer<int32_t>({1, 2, 3, 4});
  ExpectRejected({.src = &ints, .dst = &dst_, .size = kFloat},
                 "different element types");
  ExpectRejected({.src = &src_, .dst = &ints, .size = kFloat},
                 "different element types");
  EXPECT_THAT(Values<int32_t>(ints), ElementsAre(1, 2, 3, 4));
}

TEST_F(HostTensorBufferCopierInvalidTest, PartsOfElements) {
  ExpectRejected({.src = &src_, .src_offset = 2, .dst = &dst_, .size = kFloat},
                 "not a multiple of the element size 4");
  ExpectRejected({.src = &src_, .dst = &dst_, .dst_offset = 2, .size = kFloat},
                 "not a multiple of the element size 4");
  ExpectRejected({.src = &src_, .dst = &dst_, .size = kFloat + 2},
                 "not a multiple of the element size 4");
}

TEST_F(HostTensorBufferCopierInvalidTest, OverlappingRangesOfOneBuffer) {
  // Elements [0, 2) to [1, 3), and the other way round.
  ExpectRejected({.src = &dst_,
                  .dst = &dst_,
                  .dst_offset = 1 * kFloat,
                  .size = 2 * kFloat},
                 "overlapping ranges of one buffer");
  ExpectRejected({.src = &dst_,
                  .src_offset = 1 * kFloat,
                  .dst = &dst_,
                  .size = 2 * kFloat},
                 "overlapping ranges of one buffer");
  // A range onto itself.
  ExpectRejected({.src = &dst_, .dst = &dst_, .size = kFloat},
                 "overlapping ranges of one buffer");
}

TEST_F(HostTensorBufferCopierInvalidTest,
       OverlappingRangesOfOneBufferThroughADuplicate) {
  LITERT_ASSERT_OK_AND_ASSIGN(TensorBuffer duplicate, dst_.Duplicate());
  ExpectRejected({.src = &dst_,
                  .dst = &duplicate,
                  .dst_offset = 1 * kFloat,
                  .size = 2 * kFloat},
                 "overlapping ranges of one buffer");
}

TEST(CheckTensorBufferRegionCopiesTest, ChecksLikeACopyAndCopiesNothing) {
  TensorBuffer src = MakeBuffer<float>({1.0f, 2.0f});
  TensorBuffer dst = MakeBuffer<float>({-1.0f, -2.0f});
  std::vector<TensorBufferRegionCopy> copies = {
      {.src = &src, .dst = &dst, .size = 2 * kFloat}};

  EXPECT_OK(CheckTensorBufferRegionCopies(copies));
  EXPECT_OK(CheckTensorBufferRegionCopies({}));
  copies.push_back({.src = &src, .dst = &dst, .size = 3 * kFloat});
  EXPECT_THAT(
      CheckTensorBufferRegionCopies(copies),
      StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("copy 1 reads")));

  EXPECT_THAT(Values<float>(dst), ElementsAre(-1.0f, -2.0f));
}

TEST(HostCopyLockModeTest, ReadsABufferThatIsOnlyASource) {
  EXPECT_EQ(HostCopyLockMode(16, /*is_source=*/true, {}),
            TensorBuffer::LockMode::kRead);
}

TEST(HostCopyLockModeTest, WritesABufferThatIsOverwrittenCompletely) {
  EXPECT_EQ(
      HostCopyLockMode(16, /*is_source=*/false, {{.begin = 0, .end = 16}}),
      TensorBuffer::LockMode::kWrite);
  // In several pieces, out of order, overlapping.
  EXPECT_EQ(HostCopyLockMode(16, /*is_source=*/false,
                             {{.begin = 8, .end = 16},
                              {.begin = 0, .end = 4},
                              {.begin = 2, .end = 9}}),
            TensorBuffer::LockMode::kWrite);
}

TEST(HostCopyLockModeTest, KeepsTheBytesThatAreNotOverwritten) {
  // The first bytes are missing.
  EXPECT_EQ(
      HostCopyLockMode(16, /*is_source=*/false, {{.begin = 4, .end = 16}}),
      TensorBuffer::LockMode::kReadWrite);
  // The last bytes are missing.
  EXPECT_EQ(
      HostCopyLockMode(16, /*is_source=*/false, {{.begin = 0, .end = 12}}),
      TensorBuffer::LockMode::kReadWrite);
  // Bytes in the middle are missing.
  EXPECT_EQ(HostCopyLockMode(16, /*is_source=*/false,
                             {{.begin = 0, .end = 4}, {.begin = 8, .end = 16}}),
            TensorBuffer::LockMode::kReadWrite);
  EXPECT_EQ(HostCopyLockMode(16, /*is_source=*/false,
                             {{.begin = 9, .end = 16}, {.begin = 0, .end = 8}}),
            TensorBuffer::LockMode::kReadWrite);
}

TEST(HostCopyLockModeTest, KeepsTheBytesOfABufferThatIsAlsoRead) {
  EXPECT_EQ(HostCopyLockMode(16, /*is_source=*/true, {{.begin = 0, .end = 16}}),
            TensorBuffer::LockMode::kReadWrite);
}

TEST(MtpOptInTest, IsOnForOne) { EXPECT_EQ(ParseMtpOptIn("1"), MtpOptIn::kOn); }

TEST(MtpOptInTest, IsOffWhenNotSetEmptyOrZero) {
  EXPECT_EQ(ParseMtpOptIn(nullptr), MtpOptIn::kOff);
  EXPECT_EQ(ParseMtpOptIn(""), MtpOptIn::kOff);
  EXPECT_EQ(ParseMtpOptIn("0"), MtpOptIn::kOff);
}

TEST(MtpOptInTest, IsMalformedForAnythingElse) {
  for (const char* value : {"banana", "2", "-1", "01", "10", "00", "1 ", " 1",
                            " ", "true", "on", "yes", "1\n", "0x1"}) {
    EXPECT_EQ(ParseMtpOptIn(value), MtpOptIn::kMalformed)
        << "'" << value << "'";
  }
}

void SetTestEnv(const char* name, const char* value) {
#if defined(_WIN32)
  _putenv_s(name, value == nullptr ? "" : value);
#else
  if (value == nullptr) {
    unsetenv(name);
  } else {
    setenv(name, value, /*overwrite=*/1);
  }
#endif
}

// A variable that nothing but these tests reads, set for the life of the
// object.
class ScopedTestVariable {
 public:
  static constexpr char kName[] =
      "LITERT_NVIDIA_MTP_VARIABLE_OF_THE_COPIER_TEST";

  // Null leaves the variable unset.
  explicit ScopedTestVariable(const char* value) { SetTestEnv(kName, value); }
  ~ScopedTestVariable() { SetTestEnv(kName, nullptr); }
  ScopedTestVariable(const ScopedTestVariable&) = delete;
  ScopedTestVariable& operator=(const ScopedTestVariable&) = delete;
};

// The messages that ReadMtpOptIn() handed to RecordWarning().
std::vector<std::string>& Warnings() {
  static auto* const warnings = new std::vector<std::string>();
  return *warnings;
}

void RecordWarning(absl::string_view message) {
  Warnings().emplace_back(message);
}

TEST(ReadMtpOptInTest, ReadsOneAsOnWithoutAWarning) {
  Warnings().clear();
  const ScopedTestVariable variable("1");

  EXPECT_TRUE(ReadMtpOptIn(ScopedTestVariable::kName, &RecordWarning));

  EXPECT_THAT(Warnings(), ::testing::IsEmpty());
}

TEST(ReadMtpOptInTest, ReadsNotSetEmptyAndZeroAsOffWithoutAWarning) {
  Warnings().clear();
  for (const char* value : {static_cast<const char*>(nullptr), "", "0"}) {
    const ScopedTestVariable variable(value);

    EXPECT_FALSE(ReadMtpOptIn(ScopedTestVariable::kName, &RecordWarning));
  }

  EXPECT_THAT(Warnings(), ::testing::IsEmpty());
}

TEST(ReadMtpOptInTest, ReadsAMalformedValueAsOffWithOneWarningThatNamesIt) {
  Warnings().clear();
  const ScopedTestVariable variable("banana");

  EXPECT_FALSE(ReadMtpOptIn(ScopedTestVariable::kName, &RecordWarning));

  EXPECT_THAT(Warnings(),
              ElementsAre(::testing::AllOf(HasSubstr(ScopedTestVariable::kName),
                                           HasSubstr("banana"))));
}

TEST(ReadMtpOptInTest, NeedsNobodyToWarn) {
  const ScopedTestVariable variable("2");

  EXPECT_FALSE(ReadMtpOptIn(ScopedTestVariable::kName, /*warn=*/nullptr));
}

TEST(MtpStatsOptedInTest, KeepsWhatItReadFirst) {
  constexpr char kVariable[] = "LITERT_NVIDIA_MTP_STATS";
  // Whatever the test runs with: the first call of the process reads it.
  const char* initial = std::getenv(kVariable);
  const std::optional<std::string> initial_value =
      initial != nullptr ? std::optional<std::string>(initial) : std::nullopt;
  const bool first = MtpStatsOptedIn(&RecordWarning);
  EXPECT_EQ(first, ParseMtpOptIn(initial) == MtpOptIn::kOn);

  // Neither the opposite value nor a malformed one changes the answer, and
  // nothing is read, so nothing is warned of.
  Warnings().clear();
  SetTestEnv(kVariable, first ? "0" : "1");
  EXPECT_EQ(MtpStatsOptedIn(&RecordWarning), first);
  SetTestEnv(kVariable, "banana");
  EXPECT_EQ(MtpStatsOptedIn(&RecordWarning), first);
  EXPECT_THAT(Warnings(), ::testing::IsEmpty());

  SetTestEnv(kVariable,
             initial_value.has_value() ? initial_value->c_str() : nullptr);
}

TEST(HostTensorBufferCopierTest, DefaultOffHasNoDeferredRuns) {
  const std::unique_ptr<TensorBufferCopier> copier =
      CreateHostTensorBufferCopier();

  EXPECT_FALSE(copier->SupportsDeferredRuns());
  EXPECT_THAT(copier->BeginDeferred(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  EXPECT_THAT(copier->EndDeferred(),
              StatusIs(absl::StatusCode::kFailedPrecondition));
  // Refusing a scope leaves the copier as it was.
  TensorBuffer src = MakeBuffer<float>({1.0f, 2.0f});
  TensorBuffer dst = MakeBuffer<float>({-1.0f, -2.0f});
  const std::vector<TensorBufferRegionCopy> copies = {
      {.src = &src, .dst = &dst, .size = 2 * kFloat}};
  ASSERT_OK(copier->Copy(copies));
  EXPECT_THAT(Values<float>(dst), ElementsAre(1.0f, 2.0f));
}

TEST(HostTensorBufferCopierTest, DefaultOffFeedsNoTokenEmbeddings) {
  const std::unique_ptr<TensorBufferCopier> copier =
      CreateHostTensorBufferCopier();
  TensorBuffer embeddings = MakeBuffer<float>({-1.0f, -2.0f, -3.0f, -4.0f});
  TensorBuffer ids = MakeBuffer<int32_t>({7, 8});

  EXPECT_FALSE(copier->CanFeedTokenEmbeddings(embeddings));
  // A token of the host, and one of a buffer.
  EXPECT_THAT(copier->FeedTokenEmbedding(TokenSource{.id = 7}, embeddings,
                                         /*dst_offset=*/0),
              StatusIs(absl::StatusCode::kUnimplemented));
  EXPECT_THAT(copier->FeedTokenEmbedding(TokenSource{.ids = &ids, .index = 1},
                                         embeddings, /*dst_offset=*/2 * kFloat),
              StatusIs(absl::StatusCode::kUnimplemented));

  EXPECT_THAT(Values<float>(embeddings),
              ElementsAre(-1.0f, -2.0f, -3.0f, -4.0f));
}

}  // namespace
}  // namespace litert::lm::nvidia
