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

#include "omni/testing/test_bundle_utils.h"

#include <cstdint>
#include <filesystem>  // NOLINT: Required for TempDir path joining.
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_compiled_model.h"  // from @litert
#include "litert/cc/litert_environment.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "schema/core/litertlm_header_schema_generated.h"
#include "support/util/test_utils.h"  // IWYU pragma: keep
#include "tflite/schema/schema_generated.h"  // from @litert

namespace litert::omni {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;

TEST(TestBundleUtilsTest, MultiSignatureSupportsFloat32Int32Int64Outputs) {
  const std::string tflite_bytes = BuildMultiSignatureTfliteModelBuffer({
      TestSignatureSpec{
          .key = "sig_float",
          .inputs = {{"x", {1, 2}, tflite::TensorType_FLOAT32}},
          .outputs = {{"y", {1, 2}, tflite::TensorType_FLOAT32, {1.5f, -2.5f}}},
      },
      TestSignatureSpec{
          .key = "sig_int",
          .inputs = {{"ids", {1, 2}, tflite::TensorType_INT32}},
          .outputs =
              {{"out32", {1, 2}, tflite::TensorType_INT32, {}, {10, -20}},
               {"out64",
                {1, 2},
                tflite::TensorType_INT64,
                {},
                {},
                {100LL, -200LL}}},
      },
  });

  auto env_or = ::litert::Environment::Create({});
  ASSERT_TRUE(env_or.HasValue());
  ASSERT_OK_AND_ASSIGN(auto model, CompileTestCpuModel(*env_or, tflite_bytes));

  auto in_f_or = model.CreateInputBuffer("sig_float", "x");
  ASSERT_TRUE(in_f_or.HasValue());
  auto out_f_or = model.CreateOutputBuffer("sig_float", "y");
  ASSERT_TRUE(out_f_or.HasValue());
  std::vector<litert::TensorBuffer> in_fs;
  in_fs.push_back(std::move(*in_f_or));
  std::vector<litert::TensorBuffer> out_fs;
  out_fs.push_back(std::move(*out_f_or));
  ASSERT_TRUE(model.Run("sig_float", in_fs, out_fs).HasValue());
  float got_f[2] = {};
  ASSERT_TRUE(out_fs[0].Read(absl::MakeSpan(got_f)).HasValue());
  EXPECT_THAT(got_f, ElementsAre(1.5f, -2.5f));

  auto in_i_or = model.CreateInputBuffer("sig_int", "ids");
  ASSERT_TRUE(in_i_or.HasValue());
  auto out_32_or = model.CreateOutputBuffer("sig_int", "out32");
  ASSERT_TRUE(out_32_or.HasValue());
  auto out_64_or = model.CreateOutputBuffer("sig_int", "out64");
  ASSERT_TRUE(out_64_or.HasValue());
  std::vector<litert::TensorBuffer> in_is;
  in_is.push_back(std::move(*in_i_or));
  std::vector<litert::TensorBuffer> out_is;
  out_is.push_back(std::move(*out_32_or));
  out_is.push_back(std::move(*out_64_or));
  ASSERT_TRUE(model.Run("sig_int", in_is, out_is).HasValue());

  int32_t got_32[2] = {};
  int64_t got_64[2] = {};
  ASSERT_TRUE(out_is[0].Read(absl::MakeSpan(got_32)).HasValue());
  ASSERT_TRUE(out_is[1].Read(absl::MakeSpan(got_64)).HasValue());
  EXPECT_THAT(got_32, ElementsAre(10, -20));
  EXPECT_THAT(got_64, ElementsAre(100LL, -200LL));
}

TEST(TestBundleUtilsTest, WriteLitertLmTestBundleAndZlibSection) {
  const std::string tflite_bytes = BuildMinimalTfliteModelBuffer(
      {{"in", {1, 2}, tflite::TensorType_FLOAT32}},
      {{"out", {1, 2}, tflite::TensorType_FLOAT32, {0.25f, 0.75f}}});
  ASSERT_OK_AND_ASSIGN(
      TestBundleSection tok_section,
      MakeZlibTokenizerSection(lm::schema::AnySectionDataType_HF_Tokenizer_Zlib,
                               R"({"model":{}})"));
  const std::filesystem::path bundle_path =
      std::filesystem::path(::testing::TempDir()) / "unit_test_bundle.litertlm";
  ASSERT_OK(WriteLitertLmTestBundle(
      bundle_path,
      {
          MakeTfLiteModelSection("tf_lite_text_encoder", tflite_bytes),
          MakeGenericBinarySection("custom_shard", "payload"),
          std::move(tok_section),
      }));

  ASSERT_OK_AND_ASSIGN(std::string bytes, ReadTestFileBytes(bundle_path));
  EXPECT_GE(bytes.size(), 16384u);
  EXPECT_EQ(bytes.substr(0, 8), "LITERTLM");
}

TEST(TestBundleUtilsTest, PngAndWavRoundTripAndValidation) {
  const std::filesystem::path png_path =
      std::filesystem::path(::testing::TempDir()) / "test.png";
  const std::vector<uint8_t> rgb(4 * 3 * 3, 128);
  ASSERT_OK(WriteTestPngFile(png_path, rgb, /*width=*/4, /*height=*/3,
                             /*channels=*/3));
  ASSERT_OK_AND_ASSIGN(ParsedPngHeader hdr, ParsePngHeader(png_path));
  EXPECT_EQ(hdr.width, 4u);
  EXPECT_EQ(hdr.height, 3u);
  EXPECT_EQ(hdr.bit_depth, 8u);
  EXPECT_EQ(hdr.color_type, 2u);

  EXPECT_THAT(EncodePngBytes(rgb, /*width=*/0, /*height=*/3, /*channels=*/3),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(EncodePngBytes(rgb, /*width=*/4, /*height=*/3, /*channels=*/2),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(EncodePngBytes(rgb, /*width=*/4, /*height=*/3, /*channels=*/5),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      EncodePngBytes(rgb, /*width=*/1 << 29, /*height=*/2, /*channels=*/3),
      StatusIs(absl::StatusCode::kInvalidArgument));

  const std::filesystem::path wav_path =
      std::filesystem::path(::testing::TempDir()) / "test.wav";
  const std::vector<float> pcm = MakeTestSinePcm(160, 440.0f, 16000);
  ASSERT_OK(WriteTestWavFile(wav_path, pcm, /*sample_rate_hz=*/16000));
  ASSERT_OK_AND_ASSIGN(ParsedPcmWav parsed, ParsePcmWavFile(wav_path));
  EXPECT_EQ(parsed.audio_format, 1u);
  EXPECT_EQ(parsed.num_channels, 1u);
  EXPECT_EQ(parsed.sample_rate_hz, 16000u);
  EXPECT_EQ(parsed.bits_per_sample, 16u);
  EXPECT_EQ(parsed.samples.size(), 160u);
}

}  // namespace
}  // namespace litert::omni
