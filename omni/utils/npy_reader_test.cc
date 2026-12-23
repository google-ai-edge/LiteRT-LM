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

#include "omni/utils/npy_reader.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>  // NOLINT
#include <fstream>
#include <ios>
#include <limits>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "support/util/test_utils.h"  // IWYU pragma: keep

namespace litert::omni {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

// Builds a NumPy `.npy` payload matching `numpy.save(path, arr)` output:
//   import numpy as np
//   # e.g. S=256 -> (1, 128, 16, 16), S=512 -> (1, 128, 32, 32),
//   #      S=1024 -> (1, 128, 64, 64), or multi-latent K=16 ->
//   #      (16, 128, H/16, W/16)
//   k, p, i, j = np.meshgrid(np.arange(K), np.arange(128), np.arange(Hg),
//                            np.arange(Wg), indexing='ij')
//   x = (k * 524288 + p * 4096 + i * 64 + j).astype('<f4')
//   np.save('latents.npy', x)
std::string BuildNpyBytes(uint8_t major, uint8_t minor, absl::string_view descr,
                          bool fortran_order, absl::Span<const int64_t> shape,
                          absl::Span<const float> values) {
  std::string shape_str = "(";
  shape_str += absl::StrJoin(shape, ", ");
  if (shape.size() == 1) {
    shape_str.push_back(',');
  }
  shape_str.push_back(')');
  std::string dict = absl::StrCat(
      "{'descr': '", descr,
      "', 'fortran_order': ", fortran_order ? "True" : "False",
      ", 'shape': ", shape_str, ", }");
  const size_t preamble_len = (major == 1) ? 10 : 12;
  const size_t unpadded = preamble_len + dict.size() + 1;
  const size_t pad = (64 - (unpadded % 64)) % 64;
  dict.append(pad, ' ');
  dict.push_back('\n');

  std::string out;
  out.append("\x93NUMPY", 6);
  out.push_back(static_cast<char>(major));
  out.push_back(static_cast<char>(minor));
  const uint32_t header_len = static_cast<uint32_t>(dict.size());
  if (major == 1) {
    out.push_back(static_cast<char>(header_len & 0xFF));
    out.push_back(static_cast<char>((header_len >> 8) & 0xFF));
  } else {
    out.push_back(static_cast<char>(header_len & 0xFF));
    out.push_back(static_cast<char>((header_len >> 8) & 0xFF));
    out.push_back(static_cast<char>((header_len >> 16) & 0xFF));
    out.push_back(static_cast<char>((header_len >> 24) & 0xFF));
  }
  out.append(dict);
  for (float v : values) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    out.push_back(static_cast<char>(bits & 0xFF));
    out.push_back(static_cast<char>((bits >> 8) & 0xFF));
    out.push_back(static_cast<char>((bits >> 16) & 0xFF));
    out.push_back(static_cast<char>((bits >> 24) & 0xFF));
  }
  return out;
}

TEST(NpyReaderTest, AcceptsNpyV1V2V3AndReadsFromFile) {
  const std::vector<float> vals = {1.5f, -2.25f, 0.0f, 42.0f};
  for (uint8_t major : {uint8_t{1}, uint8_t{2}, uint8_t{3}}) {
    const std::string bytes =
        BuildNpyBytes(major, 0, "<f4", /*fortran_order=*/false, {1, 2, 1, 2},
                      vals);
    ASSERT_OK_AND_ASSIGN(NpyFloat32Array arr, ParseNpyFloat32(bytes));
    EXPECT_THAT(arr.shape, ElementsAre(1, 2, 1, 2));
    EXPECT_EQ(arr.data, vals);
  }

  // Round-trip through file I/O.
  const std::filesystem::path npy_path =
      std::filesystem::path(::testing::TempDir()) / "valid_v1.npy";
  {
    std::ofstream out(npy_path, std::ios::binary);
    const std::string bytes =
        BuildNpyBytes(1, 0, "<f4", /*fortran_order=*/false, {1, 2, 1, 2}, vals);
    out.write(bytes.data(), bytes.size());
    ASSERT_TRUE(out.good());
  }
  ASSERT_OK_AND_ASSIGN(NpyFloat32Array from_file,
                       ReadNpyFloat32File(npy_path.string()));
  EXPECT_THAT(from_file.shape, ElementsAre(1, 2, 1, 2));
  EXPECT_EQ(from_file.data, vals);
  std::filesystem::remove(npy_path);
}

TEST(NpyReaderTest, RejectsInvalidMagicVersionDtypeOrderPayloadAndNonFinite) {
  const std::vector<float> vals = {1.0f, 2.0f};

  // Bad magic.
  EXPECT_THAT(ParseNpyFloat32("NOT_A_NPY_BUFFER_LONG_ENOUGH"),
              StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("magic")));

  // Unsupported version.
  {
    std::string bad_ver = BuildNpyBytes(1, 0, "<f4", false, {2}, vals);
    bad_ver[6] = 4;
    EXPECT_THAT(ParseNpyFloat32(bad_ver),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         testing::AllOf(HasSubstr("1.0"), HasSubstr("4.0"))));
  }

  // Big-endian float32.
  EXPECT_THAT(ParseNpyFloat32(BuildNpyBytes(1, 0, ">f4", false, {2}, vals)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       testing::AllOf(HasSubstr("<f4"), HasSubstr(">f4"))));

  // Other dtypes (fp16, fp64, int32).
  for (absl::string_view bad_dtype : {"<f2", "<f8", "<i4"}) {
    EXPECT_THAT(
        ParseNpyFloat32(BuildNpyBytes(1, 0, bad_dtype, false, {2}, vals)),
        StatusIs(absl::StatusCode::kInvalidArgument,
                 testing::AllOf(HasSubstr("<f4"), HasSubstr(bad_dtype))));
  }

  // Fortran order.
  EXPECT_THAT(ParseNpyFloat32(BuildNpyBytes(1, 0, "<f4", true, {2}, vals)),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       testing::AllOf(HasSubstr("False"), HasSubstr("True"))));

  // Truncated payload.
  {
    std::string trunc = BuildNpyBytes(1, 0, "<f4", false, {2}, vals);
    trunc.pop_back();
    EXPECT_THAT(ParseNpyFloat32(trunc),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         testing::AllOf(HasSubstr("8"), HasSubstr("7"))));
  }

  // Oversized payload.
  {
    std::string extra = BuildNpyBytes(1, 0, "<f4", false, {2}, vals);
    extra.push_back('\0');
    EXPECT_THAT(ParseNpyFloat32(extra),
                StatusIs(absl::StatusCode::kInvalidArgument,
                         testing::AllOf(HasSubstr("8"), HasSubstr("9"))));
  }

  // Non-finite values (NaN, +Inf, -Inf).
  for (float bad : {std::numeric_limits<float>::quiet_NaN(),
                    std::numeric_limits<float>::infinity(),
                    -std::numeric_limits<float>::infinity()}) {
    EXPECT_THAT(
        ParseNpyFloat32(BuildNpyBytes(1, 0, "<f4", false, {2}, {1.0f, bad})),
        StatusIs(absl::StatusCode::kInvalidArgument, HasSubstr("Non-finite")));
  }

  // Oversized 64-bit dimensions (including with a zero dimension, which would
  // otherwise bypass naive size_t narrowing on 32-bit platforms).
  constexpr int64_t kDim2Pow32 = int64_t{1} << 32;
  EXPECT_THAT(
      ParseNpyFloat32(BuildNpyBytes(1, 0, "<f4", false, {0, kDim2Pow32}, {})),
      StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(
      ParseNpyFloat32(BuildNpyBytes(1, 0, "<f4", false, {kDim2Pow32}, {})),
      StatusIs(absl::StatusCode::kInvalidArgument));

  // GetInitLatentNpySlice rejects dimensions exceeding kMaxNpyElements.
  NpyFloat32Array huge_slice_npy;
  huge_slice_npy.shape = {1, 1, 1, kDim2Pow32};
  EXPECT_THAT(GetInitLatentNpySlice(huge_slice_npy, 0),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // TransposeNchwLatentToPacked rejects overflowing dimensions.
  EXPECT_THAT(TransposeNchwLatentToPacked({}, /*channels=*/100000,
                                          /*grid_h=*/100000, /*grid_w=*/100000),
              StatusIs(absl::StatusCode::kInvalidArgument));

  // ReadNpyFloat32File rejects directories and oversized v2 header lengths.
  EXPECT_THAT(ReadNpyFloat32File(::testing::TempDir()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("regular file")));
  const std::filesystem::path bad_hdr_path =
      std::filesystem::path(::testing::TempDir()) / "huge_v2_header.npy";
  {
    std::string bad_hdr = "\x93NUMPY";
    bad_hdr.push_back(2);
    bad_hdr.push_back(0);
    // Header length = 0x10000000 (256 MiB) > kMaxNpyHeaderBytes.
    bad_hdr.push_back(0x00);
    bad_hdr.push_back(0x00);
    bad_hdr.push_back(0x00);
    bad_hdr.push_back(0x10);
    std::ofstream out(bad_hdr_path, std::ios::binary);
    out.write(bad_hdr.data(), static_cast<std::streamsize>(bad_hdr.size()));
    ASSERT_TRUE(out.good());
  }
  EXPECT_THAT(ReadNpyFloat32File(bad_hdr_path.string()),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       HasSubstr("header length")));
  std::filesystem::remove(bad_hdr_path);
}

TEST(NpyReaderTest, ValidatesRankAndInitLatentShapeWithExpectedVsActual) {
  EXPECT_OK(ValidateInitLatentNpyShape({1, 128, 16, 16}, 16, 16));
  EXPECT_OK(ValidateInitLatentNpyShape({16, 128, 32, 32}, 32, 32));
  EXPECT_OK(ValidateInitLatentNpyShape({4, 128, 64, 64}, 64, 64));

  // Rank != 4.
  EXPECT_THAT(ValidateInitLatentNpyShape({128, 16, 16}, 16, 16),
              StatusIs(absl::StatusCode::kInvalidArgument,
                       testing::AllOf(HasSubstr("rank 4"), HasSubstr("rank 3"),
                                      HasSubstr("(K>=1, 128, 16, 16)"),
                                      HasSubstr("(128, 16, 16)"))));

  // K == 0 rejected.
  EXPECT_THAT(
      ValidateInitLatentNpyShape({0, 128, 16, 16}, 16, 16),
      StatusIs(absl::StatusCode::kInvalidArgument,
               testing::AllOf(HasSubstr("(K>=1, 128, 16, 16)"),
                              HasSubstr("(0, 128, 16, 16)"))));

  // Channel mismatch.
  EXPECT_THAT(
      ValidateInitLatentNpyShape({1, 32, 16, 16}, 16, 16),
      StatusIs(absl::StatusCode::kInvalidArgument,
               testing::AllOf(HasSubstr("(K>=1, 128, 16, 16)"),
                              HasSubstr("(1, 32, 16, 16)"))));

  // Spatial grid mismatch.
  EXPECT_THAT(
      ValidateInitLatentNpyShape({1, 128, 32, 32}, 16, 16),
      StatusIs(absl::StatusCode::kInvalidArgument,
               testing::AllOf(HasSubstr("(K>=1, 128, 16, 16)"),
                              HasSubstr("(1, 128, 32, 32)"))));
}

TEST(NpyReaderTest, TransposeNchwLatentToPackedExhaustiveAndIndexPattern) {
  // 1. Exhaustive check on small grid: C=128, Hg=2, Wg=3.
  constexpr int kC = 128;
  constexpr int kSmallH = 2;
  constexpr int kSmallW = 3;
  std::vector<float> small_nchw(kC * kSmallH * kSmallW);
  for (int c = 0; c < kC; ++c) {
    for (int h = 0; h < kSmallH; ++h) {
      for (int w = 0; w < kSmallW; ++w) {
        small_nchw[(c * kSmallH + h) * kSmallW + w] =
            static_cast<float>(c * 100 + h * 10 + w);
      }
    }
  }
  ASSERT_OK_AND_ASSIGN(
      std::vector<float> small_packed,
      TransposeNchwLatentToPacked(small_nchw, kC, kSmallH, kSmallW));
  ASSERT_EQ(small_packed.size(), small_nchw.size());
  for (int h = 0; h < kSmallH; ++h) {
    for (int w = 0; w < kSmallW; ++w) {
      for (int c = 0; c < kC; ++c) {
        EXPECT_FLOAT_EQ(small_packed[(h * kSmallW + w) * kC + c],
                        small_nchw[(c * kSmallH + h) * kSmallW + w]);
      }
    }
  }

  // 2. RNG-free index pattern exact layout check across K=2 and S=256 (16x16),
  // S=512 (32x32), and S=1024 (64x64):
  //   x[k, p, i, j] = k * 524288 + p * 4096 + i * 64 + j.
  for (const int img_size : {256, 512, 1024}) {
    const int grid = img_size / 16;
    const int k_count = (img_size == 1024) ? 1 : 2;
    const size_t slice_elems = static_cast<size_t>(kC) * grid * grid;
    std::vector<float> raw(static_cast<size_t>(k_count) * slice_elems);
    for (int k = 0; k < k_count; ++k) {
      for (int p = 0; p < kC; ++p) {
        for (int i = 0; i < grid; ++i) {
          for (int j = 0; j < grid; ++j) {
            const size_t idx = static_cast<size_t>(k) * slice_elems +
                               (static_cast<size_t>(p) * grid + i) * grid + j;
            raw[idx] = static_cast<float>(k * 524288 + p * 4096 + i * 64 + j);
          }
        }
      }
    }
    const std::string npy_bytes = BuildNpyBytes(
        /*major=*/1, /*minor=*/0, "<f4", /*fortran_order=*/false,
        {k_count, kC, grid, grid}, raw);
    ASSERT_OK_AND_ASSIGN(NpyFloat32Array parsed, ParseNpyFloat32(npy_bytes));
    ASSERT_OK(ValidateInitLatentNpyShape(parsed.shape, grid, grid));
    for (int k = 0; k < k_count; ++k) {
      const absl::Span<const float> slice(
          parsed.data.data() + static_cast<size_t>(k) * slice_elems,
          slice_elems);
      ASSERT_OK_AND_ASSIGN(std::vector<float> packed,
                           TransposeNchwLatentToPacked(slice, kC, grid, grid));
      // Spot-check corners + stride transitions and full slice for S=256.
      if (img_size == 256) {
        for (int i = 0; i < grid; ++i) {
          for (int j = 0; j < grid; ++j) {
            for (int p = 0; p < kC; ++p) {
              const float expected =
                  static_cast<float>(k * 524288 + p * 4096 + i * 64 + j);
              EXPECT_FLOAT_EQ(packed[(i * grid + j) * kC + p], expected);
            }
          }
        }
      } else {
        for (int i : {0, 1, grid / 2, grid - 1}) {
          for (int j : {0, 1, grid / 2, grid - 1}) {
            for (int p : {0, 1, 63, 127}) {
              const float expected =
                  static_cast<float>(k * 524288 + p * 4096 + i * 64 + j);
              EXPECT_FLOAT_EQ(packed[(i * grid + j) * kC + p], expected);
            }
          }
        }
      }
    }
  }
}

TEST(NpyReaderTest, TransposePackedToNchwAndNpyV1WriterRoundTrip) {
  constexpr int kC = 128;
  constexpr int kG = 16;
  constexpr size_t kElems = static_cast<size_t>(kC) * kG * kG;
  std::vector<float> orig(kElems);
  for (int p = 0; p < kC; ++p) {
    for (int i = 0; i < kG; ++i) {
      for (int j = 0; j < kG; ++j) {
        orig[(static_cast<size_t>(p) * kG + i) * kG + j] =
            static_cast<float>(p * 4096 + i * 64 + j);
      }
    }
  }
  ASSERT_OK_AND_ASSIGN(const std::vector<float> packed,
                       TransposeNchwLatentToPacked(orig, kC, kG, kG));
  ASSERT_OK_AND_ASSIGN(const std::vector<float> roundtrip,
                       TransposePackedLatentToNchw(packed, kC, kG, kG));
  EXPECT_EQ(roundtrip, orig);

  const std::filesystem::path dir =
      std::filesystem::path(::testing::TempDir()) / "npy_writer_test";
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  const std::filesystem::path out_path = dir / "final_latent.npy";
  ASSERT_OK(
      WriteNpyV1Float32File(out_path.string(), {1, kC, kG, kG}, roundtrip));

  // Verify NPY v1.0 magic/version header and bit-exact read-back.
  {
    std::ifstream raw_in(out_path, std::ios::binary);
    ASSERT_TRUE(raw_in.is_open());
    char preamble[8] = {};
    raw_in.read(preamble, 8);
    ASSERT_EQ(std::string(preamble, 6), "\x93NUMPY");
    EXPECT_EQ(preamble[6], 1);
    EXPECT_EQ(preamble[7], 0);
  }
  ASSERT_OK_AND_ASSIGN(const NpyFloat32Array loaded,
                       ReadNpyFloat32File(out_path.string()));
  EXPECT_EQ(loaded.shape, (std::vector<int64_t>{1, kC, kG, kG}));
  EXPECT_EQ(loaded.data, orig);
  std::filesystem::remove_all(dir);

  // Overflowing dimensions in TransposePackedLatentToNchw and oversized 64-bit
  // dimensions in SerializeNpyV1Float32 are rejected before allocation/cast.
  EXPECT_THAT(TransposePackedLatentToNchw({}, /*channels=*/100000,
                                          /*grid_h=*/100000, /*grid_w=*/100000),
              StatusIs(absl::StatusCode::kInvalidArgument));
  constexpr int64_t kDim2Pow32 = int64_t{1} << 32;
  EXPECT_THAT(SerializeNpyV1Float32({0, kDim2Pow32}, {}),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(SerializeNpyV1Float32({kDim2Pow32}, {}),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace litert::omni
