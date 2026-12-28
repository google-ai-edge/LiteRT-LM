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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_UTILS_NPY_READER_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_UTILS_NPY_READER_H_

#include <cstdint>
#include <string>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::omni {

// Parsed contents of a C-contiguous little-endian float32 (dtype '<f4') `.npy`
// array.
struct NpyFloat32Array {
  std::vector<int64_t> shape;
  std::vector<float> data;
};

// Parses an in-memory NumPy `.npy` buffer (v1.0, v2.0, or v3.0).
// Requires dtype '<f4', C-order ('fortran_order': False), exact payload byte
// length matching `shape`, and all elements finite. Returns `InvalidArgument`
// naming expected vs actual on any validation failure.
absl::StatusOr<NpyFloat32Array> ParseNpyFloat32(absl::string_view bytes);

// Reads and parses a `.npy` file from `path` using `ParseNpyFloat32`.
absl::StatusOr<NpyFloat32Array> ReadNpyFloat32File(absl::string_view path);

// Validates that `shape` has rank 4 and equals
// `(K, expected_channels, expected_grid_h, expected_grid_w)` with `K >= 1`.
// Returns `InvalidArgument` naming expected vs actual otherwise.
absl::Status ValidateInitLatentNpyShape(absl::Span<const int64_t> shape,
                                        int expected_grid_h,
                                        int expected_grid_w,
                                        int expected_channels = 128);

// Returns a view of slice `image_index % K` (`[C * Hg * Wg]` floats) from a
// rank-4 `(K, C, Hg, Wg)` float32 NPY array. Returns `InvalidArgument` if
// `npy.shape` is not rank-4 with positive dimensions or `npy.data.size()` does
// not match the product of `npy.shape`.
absl::StatusOr<absl::Span<const float>> GetInitLatentNpySlice(
    const NpyFloat32Array& npy, size_t image_index);

// Transposes a single C-contiguous NCHW latent slice `[channels, grid_h,
// grid_w]` into packed token-major layout `[grid_h * grid_w, channels]`:
//   packed[(h * grid_w + w) * channels + c] =
//       nchw_slice[(c * grid_h + h) * grid_w + w].
absl::StatusOr<std::vector<float>> TransposeNchwLatentToPacked(
    absl::Span<const float> nchw_slice, int channels, int grid_h, int grid_w);

// Inverse of `TransposeNchwLatentToPacked`: transposes packed token-major
// latents `[grid_h * grid_w, channels]` into C-contiguous NCHW `[channels,
// grid_h, grid_w]`:
//   nchw[(c * grid_h + h) * grid_w + w] =
//       packed[(h * grid_w + w) * channels + c].
absl::StatusOr<std::vector<float>> TransposePackedLatentToNchw(
    absl::Span<const float> packed, int channels, int grid_h, int grid_w);

// Serializes `data` with shape `shape` as an NPY v1.0 little-endian float32
// (`'<f4'`, C-order) binary buffer.
absl::StatusOr<std::string> SerializeNpyV1Float32(
    absl::Span<const int64_t> shape, absl::Span<const float> data);

// Writes `data` with shape `shape` to `path` as an NPY v1.0 `'<f4'` C-order
// file.
absl::Status WriteNpyV1Float32File(absl::string_view path,
                                   absl::Span<const int64_t> shape,
                                   absl::Span<const float> data);

}  // namespace litert::omni

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_UTILS_NPY_READER_H_
