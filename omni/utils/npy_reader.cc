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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>  // NOLINT: Required for checking file type and size.
#include <fstream>
#include <ios>
#include <limits>
#include <optional>
#include <string>
#include <system_error>  // NOLINT: Required for std::error_code.
#include <utility>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/str_join.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl

namespace litert::omni {
namespace {

constexpr absl::string_view kNpyMagic("\x93NUMPY", 6);
// Cap element count so byte length fits signed 32-bit `ptrdiff_t` /
// `std::streamsize` and matches `kMaxFloatBufferElements`.
constexpr size_t kMaxNpyElements =
    static_cast<size_t>(std::numeric_limits<int>::max()) / sizeof(float);
constexpr size_t kMaxNpyHeaderBytes = size_t{1} << 20;  // 1 MiB.

absl::StatusOr<size_t> CheckedShapeElementCount(absl::Span<const int64_t> shape,
                                                absl::string_view context) {
  size_t num_elements = 1;
  for (int64_t dim : shape) {
    if (dim < 0) {
      return absl::InvalidArgumentError(
          absl::StrFormat("Invalid negative dimension %lld in %s.", dim,
                          context));
    }
    const uint64_t u64 = static_cast<uint64_t>(dim);
    if (u64 > static_cast<uint64_t>(kMaxNpyElements) ||
        u64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "%s dimension %lld exceeds maximum supported element count (%zu).",
          context, dim, kMaxNpyElements));
    }
    const size_t udim = static_cast<size_t>(u64);
    if (udim > 0 && num_elements > kMaxNpyElements / udim) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "%s element count exceeds maximum supported size (%zu).", context,
          kMaxNpyElements));
    }
    num_elements *= udim;
  }
  return num_elements;
}

uint16_t ReadLeU16(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t ReadLeU32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

float ReadLeF32(const uint8_t* p) {
  const uint32_t bits = ReadLeU32(p);
  float val = 0.0f;
  std::memcpy(&val, &bits, sizeof(val));
  return val;
}

class DictScanner {
 public:
  explicit DictScanner(absl::string_view input) : input_(input) {}

  void SkipWhitespace() {
    while (pos_ < input_.size() &&
           absl::ascii_isspace(static_cast<unsigned char>(input_[pos_]))) {
      ++pos_;
    }
  }

  bool ConsumeChar(char expected) {
    SkipWhitespace();
    if (pos_ < input_.size() && input_[pos_] == expected) {
      ++pos_;
      return true;
    }
    return false;
  }

  bool AtEnd() {
    SkipWhitespace();
    return pos_ >= input_.size();
  }

  char Peek() {
    SkipWhitespace();
    return pos_ < input_.size() ? input_[pos_] : '\0';
  }

  absl::StatusOr<std::string> ParseQuotedString() {
    SkipWhitespace();
    if (pos_ >= input_.size() ||
        (input_[pos_] != '\'' && input_[pos_] != '"')) {
      return absl::InvalidArgumentError(
          "Expected quoted string in NPY header dict.");
    }
    const char quote = input_[pos_++];
    std::string out;
    while (pos_ < input_.size() && input_[pos_] != quote) {
      if (input_[pos_] == '\\' && pos_ + 1 < input_.size()) {
        ++pos_;
      }
      out.push_back(input_[pos_++]);
    }
    if (pos_ >= input_.size() || input_[pos_] != quote) {
      return absl::InvalidArgumentError(
          "Unterminated string literal in NPY header dict.");
    }
    ++pos_;
    return out;
  }

  absl::StatusOr<bool> ParseBool() {
    SkipWhitespace();
    if (input_.substr(pos_).starts_with("True")) {
      pos_ += 4;
      return true;
    }
    if (input_.substr(pos_).starts_with("False")) {
      pos_ += 5;
      return false;
    }
    return absl::InvalidArgumentError(
        absl::StrCat("Expected 'True' or 'False' for fortran_order in NPY "
                     "header dict, got '",
                     input_.substr(pos_, 16), "'."));
  }

  absl::StatusOr<std::vector<int64_t>> ParseShapeTuple() {
    if (!ConsumeChar('(')) {
      return absl::InvalidArgumentError(
          "Expected '(' for shape tuple in NPY header dict.");
    }
    std::vector<int64_t> dims;
    SkipWhitespace();
    if (ConsumeChar(')')) {
      return dims;
    }
    while (true) {
      SkipWhitespace();
      if (pos_ >= input_.size()) {
        return absl::InvalidArgumentError(
            "Unterminated shape tuple in NPY header dict.");
      }
      if (input_[pos_] == ')') {
        ++pos_;
        break;
      }
      if (input_[pos_] == '-') {
        return absl::InvalidArgumentError(
            "Negative dimension in NPY shape tuple.");
      }
      if (!absl::ascii_isdigit(static_cast<unsigned char>(input_[pos_]))) {
        return absl::InvalidArgumentError(absl::StrCat(
            "Expected non-negative integer dimension in NPY shape tuple, got '",
            input_.substr(pos_, 16), "'."));
      }
      int64_t dim = 0;
      while (pos_ < input_.size() &&
             absl::ascii_isdigit(static_cast<unsigned char>(input_[pos_]))) {
        const int digit = input_[pos_++] - '0';
        if (dim > (std::numeric_limits<int64_t>::max() - digit) / 10) {
          return absl::InvalidArgumentError(
              "Dimension overflow in NPY shape tuple.");
        }
        dim = dim * 10 + digit;
      }
      dims.push_back(dim);
      SkipWhitespace();
      if (ConsumeChar(',')) {
        continue;
      }
      if (ConsumeChar(')')) {
        break;
      }
      return absl::InvalidArgumentError(
          "Expected ',' or ')' in NPY shape tuple.");
    }
    return dims;
  }

 private:
  absl::string_view input_;
  size_t pos_ = 0;
};

struct ParsedHeader {
  std::string descr;
  bool fortran_order = false;
  std::vector<int64_t> shape;
};

absl::StatusOr<ParsedHeader> ParseHeaderDict(absl::string_view header) {
  DictScanner scanner(header);
  if (!scanner.ConsumeChar('{')) {
    return absl::InvalidArgumentError(
        "Malformed NPY header: expected '{' at start of header dictionary.");
  }

  std::optional<std::string> descr;
  std::optional<bool> fortran_order;
  std::optional<std::vector<int64_t>> shape;

  while (true) {
    if (scanner.ConsumeChar('}')) {
      break;
    }
    ABSL_ASSIGN_OR_RETURN(const std::string key, scanner.ParseQuotedString());
    if (!scanner.ConsumeChar(':')) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Malformed NPY header: expected ':' after key '", key, "'."));
    }
    if (key == "descr") {
      ABSL_ASSIGN_OR_RETURN(descr, scanner.ParseQuotedString());
    } else if (key == "fortran_order") {
      ABSL_ASSIGN_OR_RETURN(fortran_order, scanner.ParseBool());
    } else if (key == "shape") {
      ABSL_ASSIGN_OR_RETURN(shape, scanner.ParseShapeTuple());
    } else {
      return absl::InvalidArgumentError(
          absl::StrCat("Unsupported key '", key, "' in NPY header dict."));
    }
    if (scanner.ConsumeChar(',')) {
      continue;
    }
    if (scanner.ConsumeChar('}')) {
      break;
    }
    return absl::InvalidArgumentError(
        "Malformed NPY header: expected ',' or '}' after entry.");
  }

  if (!scanner.AtEnd()) {
    return absl::InvalidArgumentError(
        "Malformed NPY header: unexpected trailing characters after '}'.");
  }
  if (!descr.has_value()) {
    return absl::InvalidArgumentError("NPY header missing 'descr' field.");
  }
  if (!fortran_order.has_value()) {
    return absl::InvalidArgumentError(
        "NPY header missing 'fortran_order' field.");
  }
  if (!shape.has_value()) {
    return absl::InvalidArgumentError("NPY header missing 'shape' field.");
  }

  return ParsedHeader{
      .descr = *std::move(descr),
      .fortran_order = *fortran_order,
      .shape = *std::move(shape),
  };
}

}  // namespace

absl::StatusOr<NpyFloat32Array> ParseNpyFloat32(absl::string_view bytes) {
  if (bytes.size() < 10) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Truncated NPY buffer: expected at least 10 header bytes, got %zu.",
        bytes.size()));
  }
  if (bytes.substr(0, kNpyMagic.size()) != kNpyMagic) {
    return absl::InvalidArgumentError(
        "Invalid NPY magic header: expected '\\x93NUMPY'.");
  }

  const auto* raw = reinterpret_cast<const uint8_t*>(bytes.data());
  const uint8_t major = raw[6];
  const uint8_t minor = raw[7];
  size_t preamble_len = 0;
  size_t header_len = 0;
  if (major == 1 && minor == 0) {
    preamble_len = 10;
    header_len = ReadLeU16(raw + 8);
  } else if ((major == 2 || major == 3) && minor == 0) {
    if (bytes.size() < 12) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Truncated NPY v%u.%u header: expected at least 12 preamble bytes, "
          "got %zu.",
          major, minor, bytes.size()));
    }
    preamble_len = 12;
    header_len = ReadLeU32(raw + 8);
  } else {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Unsupported NPY version: expected 1.0, 2.0, or 3.0, got %u.%u.", major,
        minor));
  }

  if (header_len == 0 || header_len > kMaxNpyHeaderBytes ||
      header_len > bytes.size() - preamble_len) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Invalid NPY header length %zu for total buffer size %zu (preamble "
        "%zu).",
        header_len, bytes.size(), preamble_len));
  }

  const absl::string_view header_str = bytes.substr(preamble_len, header_len);
  ABSL_ASSIGN_OR_RETURN(ParsedHeader header, ParseHeaderDict(header_str));

  if (header.descr != "<f4") {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Unsupported NPY dtype: expected '<f4', got '%s'.", header.descr));
  }
  if (header.fortran_order) {
    return absl::InvalidArgumentError(
        "Unsupported NPY memory order: expected fortran_order=False (C order), "
        "got fortran_order=True.");
  }

  ABSL_ASSIGN_OR_RETURN(
      const size_t num_elements,
      CheckedShapeElementCount(header.shape, "NPY array"));

  const size_t payload_offset = preamble_len + header_len;
  const size_t payload_bytes = bytes.size() - payload_offset;
  const size_t expected_bytes = num_elements * sizeof(float);
  if (payload_bytes < expected_bytes) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Truncated NPY payload: expected %zu bytes for shape (%s), got %zu.",
        expected_bytes, absl::StrJoin(header.shape, ", "), payload_bytes));
  }
  if (payload_bytes > expected_bytes) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Oversized NPY payload: expected %zu bytes for shape (%s), got %zu.",
        expected_bytes, absl::StrJoin(header.shape, ", "), payload_bytes));
  }

  std::vector<float> data(num_elements);
  const uint8_t* payload = raw + payload_offset;
  for (size_t i = 0; i < num_elements; ++i) {
    const float value = ReadLeF32(payload + i * sizeof(float));
    if (!std::isfinite(value)) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Non-finite float32 value (%g) in NPY payload at flat index %zu.",
          value, i));
    }
    data[i] = value;
  }

  return NpyFloat32Array{
      .shape = std::move(header.shape),
      .data = std::move(data),
  };
}

absl::StatusOr<NpyFloat32Array> ReadNpyFloat32File(absl::string_view path) {
  if (path.empty()) {
    return absl::InvalidArgumentError("NPY file path must not be empty.");
  }
  const std::filesystem::path fs_path{std::string(path)};
  std::error_code ec;
  const std::filesystem::file_status st = std::filesystem::status(fs_path, ec);
  if (ec || !std::filesystem::exists(st)) {
    return absl::NotFoundError(
        absl::StrCat("Failed to open NPY file: ", path));
  }
  if (!std::filesystem::is_regular_file(st)) {
    return absl::InvalidArgumentError(
        absl::StrCat("NPY path is not a regular file: ", path));
  }
  const uint64_t file_size = std::filesystem::file_size(fs_path, ec);
  if (ec) {
    return absl::InternalError(
        absl::StrCat("Failed to determine size of NPY file: ", path));
  }

  std::ifstream file(fs_path, std::ios::binary);
  if (!file.is_open()) {
    return absl::NotFoundError(
        absl::StrCat("Failed to open NPY file: ", path));
  }

  // Stream-parse and validate the preamble and header before allocating the
  // float32 output vector so malformed or oversized files fail without large
  // allocations and valid files avoid a 2x raw-bytes + float32 memory peak.
  uint8_t preamble[12] = {};
  file.read(reinterpret_cast<char*>(preamble), 10);
  const std::streamsize preamble_read = file.gcount();
  if (preamble_read < 10) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Truncated NPY file '%s': expected at least 10 header bytes, got %d.",
        path, static_cast<int64_t>(preamble_read)));
  }
  if (absl::string_view(reinterpret_cast<const char*>(preamble),
                        kNpyMagic.size()) != kNpyMagic) {
    return absl::InvalidArgumentError(
        "Invalid NPY magic header: expected '\\x93NUMPY'.");
  }

  const uint8_t major = preamble[6];
  const uint8_t minor = preamble[7];
  size_t preamble_len = 0;
  size_t header_len = 0;
  if (major == 1 && minor == 0) {
    preamble_len = 10;
    header_len = ReadLeU16(preamble + 8);
  } else if ((major == 2 || major == 3) && minor == 0) {
    file.read(reinterpret_cast<char*>(preamble + 10), 2);
    if (file.gcount() < 2) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Truncated NPY v%u.%u header in '%s': expected at least 12 preamble "
          "bytes.",
          major, minor, path));
    }
    preamble_len = 12;
    header_len = ReadLeU32(preamble + 8);
  } else {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Unsupported NPY version: expected 1.0, 2.0, or 3.0, got %u.%u.", major,
        minor));
  }

  if (file_size < preamble_len || header_len == 0 ||
      header_len > kMaxNpyHeaderBytes ||
      static_cast<uint64_t>(header_len) > file_size - preamble_len) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Invalid NPY header length %zu for file size %u (preamble %zu).",
        header_len, file_size, preamble_len));
  }

  std::string header_str(header_len, '\0');
  file.read(header_str.data(), static_cast<std::streamsize>(header_len));
  if (static_cast<size_t>(file.gcount()) != header_len) {
    return absl::InternalError(
        absl::StrCat("Failed to read NPY header: ", path));
  }
  ABSL_ASSIGN_OR_RETURN(ParsedHeader header, ParseHeaderDict(header_str));

  if (header.descr != "<f4") {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Unsupported NPY dtype: expected '<f4', got '%s'.", header.descr));
  }
  if (header.fortran_order) {
    return absl::InvalidArgumentError(
        "Unsupported NPY memory order: expected fortran_order=False (C order), "
        "got fortran_order=True.");
  }

  ABSL_ASSIGN_OR_RETURN(
      const size_t num_elements,
      CheckedShapeElementCount(header.shape, "NPY array"));

  const uint64_t payload_offset =
      static_cast<uint64_t>(preamble_len) + static_cast<uint64_t>(header_len);
  const uint64_t payload_bytes = file_size - payload_offset;
  const uint64_t expected_bytes =
      static_cast<uint64_t>(num_elements) * sizeof(float);
  if (payload_bytes < expected_bytes) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Truncated NPY payload: expected %u bytes for shape (%s), got %u.",
        expected_bytes, absl::StrJoin(header.shape, ", "), payload_bytes));
  }
  if (payload_bytes > expected_bytes) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Oversized NPY payload: expected %u bytes for shape (%s), got %u.",
        expected_bytes, absl::StrJoin(header.shape, ", "), payload_bytes));
  }

  std::vector<float> data(num_elements);
  constexpr size_t kChunkFloats = 16384;
  std::vector<uint8_t> chunk_buf(
      std::min(num_elements, kChunkFloats) * sizeof(float));
  size_t offset = 0;
  while (offset < num_elements) {
    const size_t count = std::min(kChunkFloats, num_elements - offset);
    const size_t bytes_to_read = count * sizeof(float);
    file.read(reinterpret_cast<char*>(chunk_buf.data()),
              static_cast<std::streamsize>(bytes_to_read));
    if (static_cast<size_t>(file.gcount()) != bytes_to_read) {
      return absl::InternalError(
          absl::StrCat("Failed to read NPY payload: ", path));
    }
    for (size_t i = 0; i < count; ++i) {
      const float value = ReadLeF32(chunk_buf.data() + i * sizeof(float));
      if (!std::isfinite(value)) {
        return absl::InvalidArgumentError(absl::StrFormat(
            "Non-finite float32 value (%g) in NPY payload at flat index %zu.",
            value, offset + i));
      }
      data[offset + i] = value;
    }
    offset += count;
  }
  if (file.peek() != std::ifstream::traits_type::eof()) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Oversized NPY payload in '%s': trailing bytes past expected %u bytes.",
        path, expected_bytes));
  }

  return NpyFloat32Array{
      .shape = std::move(header.shape),
      .data = std::move(data),
  };
}

absl::Status ValidateInitLatentNpyShape(absl::Span<const int64_t> shape,
                                        int expected_grid_h,
                                        int expected_grid_w,
                                        int expected_channels) {
  if (expected_grid_h <= 0 || expected_grid_w <= 0 || expected_channels <= 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Expected init latent dimensions must be positive, got (K>=1, %d, %d, "
        "%d).",
        expected_channels, expected_grid_h, expected_grid_w));
  }
  const std::string actual = absl::StrCat("(", absl::StrJoin(shape, ", "), ")");
  const std::string expected = absl::StrFormat(
      "(K>=1, %d, %d, %d)", expected_channels, expected_grid_h,
      expected_grid_w);
  if (shape.size() != 4) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Invalid init latent NPY rank: expected rank 4 with shape %s, got rank "
        "%zu with shape %s.",
        expected, shape.size(), actual));
  }
  if (shape[0] < 1 || shape[1] != expected_channels ||
      shape[2] != expected_grid_h || shape[3] != expected_grid_w) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Invalid init latent NPY shape: expected %s, got %s.", expected,
        actual));
  }
  return absl::OkStatus();
}

absl::StatusOr<absl::Span<const float>> GetInitLatentNpySlice(
    const NpyFloat32Array& npy, size_t image_index) {
  const std::string actual =
      absl::StrCat("(", absl::StrJoin(npy.shape, ", "), ")");
  if (npy.shape.size() != 4 || npy.shape[0] < 1 || npy.shape[1] < 1 ||
      npy.shape[2] < 1 || npy.shape[3] < 1) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Invalid init latent NPY shape for slicing: expected rank-4 positive "
        "dims (K>=1, C>=1, Hg>=1, Wg>=1), got %s.",
        actual));
  }
  for (int64_t dim : npy.shape) {
    const uint64_t u64 = static_cast<uint64_t>(dim);
    if (u64 > static_cast<uint64_t>(kMaxNpyElements) ||
        u64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      return absl::InvalidArgumentError(
          "Init latent NPY shape exceeds maximum supported element count.");
    }
  }
  const size_t k = static_cast<size_t>(npy.shape[0]);
  const size_t c = static_cast<size_t>(npy.shape[1]);
  const size_t h = static_cast<size_t>(npy.shape[2]);
  const size_t w = static_cast<size_t>(npy.shape[3]);
  if (h > kMaxNpyElements / w || c > kMaxNpyElements / (h * w) ||
      k > kMaxNpyElements / (c * h * w)) {
    return absl::InvalidArgumentError(
        "Init latent NPY shape exceeds maximum supported element count.");
  }
  const size_t slice_elements = c * h * w;
  const size_t total_elements = k * slice_elements;
  if (npy.data.size() != total_elements) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "Init latent NPY element count mismatch: expected %zu for shape %s, "
        "got %zu.",
        total_elements, actual, npy.data.size()));
  }
  const size_t slice_idx = image_index % k;
  return absl::MakeConstSpan(npy.data).subspan(slice_idx * slice_elements,
                                               slice_elements);
}

absl::StatusOr<std::vector<float>> TransposeNchwLatentToPacked(
    absl::Span<const float> nchw_slice, int channels, int grid_h, int grid_w) {
  if (channels <= 0 || grid_h <= 0 || grid_w <= 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "TransposeNchwLatentToPacked dimensions must be positive, got (%d, %d, "
        "%d).",
        channels, grid_h, grid_w));
  }
  const size_t c_sz = static_cast<size_t>(channels);
  const size_t h_sz = static_cast<size_t>(grid_h);
  const size_t w_sz = static_cast<size_t>(grid_w);
  if (h_sz > kMaxNpyElements / w_sz ||
      c_sz > kMaxNpyElements / (h_sz * w_sz)) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "TransposeNchwLatentToPacked dimensions (%d, %d, %d) exceed maximum "
        "supported element count (%zu).",
        channels, grid_h, grid_w, kMaxNpyElements));
  }
  const size_t hw = h_sz * w_sz;
  const size_t expected = c_sz * hw;
  if (nchw_slice.size() != expected) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "TransposeNchwLatentToPacked expected %zu elements for (%d, %d, %d), "
        "got %zu.",
        expected, channels, grid_h, grid_w, nchw_slice.size()));
  }

  std::vector<float> packed(expected);
  for (size_t h = 0; h < h_sz; ++h) {
    for (size_t w = 0; w < w_sz; ++w) {
      const size_t token_base = (h * w_sz + w) * c_sz;
      const size_t spatial_idx = h * w_sz + w;
      for (size_t c = 0; c < c_sz; ++c) {
        packed[token_base + c] = nchw_slice[c * hw + spatial_idx];
      }
    }
  }
  return packed;
}

absl::StatusOr<std::vector<float>> TransposePackedLatentToNchw(
    absl::Span<const float> packed, int channels, int grid_h, int grid_w) {
  if (channels <= 0 || grid_h <= 0 || grid_w <= 0) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "TransposePackedLatentToNchw dimensions must be positive, got (%d, %d, "
        "%d).",
        channels, grid_h, grid_w));
  }
  const size_t c_sz = static_cast<size_t>(channels);
  const size_t h_sz = static_cast<size_t>(grid_h);
  const size_t w_sz = static_cast<size_t>(grid_w);
  if (h_sz > kMaxNpyElements / w_sz ||
      c_sz > kMaxNpyElements / (h_sz * w_sz)) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "TransposePackedLatentToNchw dimensions (%d, %d, %d) exceed maximum "
        "supported element count (%zu).",
        channels, grid_h, grid_w, kMaxNpyElements));
  }
  const size_t hw = h_sz * w_sz;
  const size_t expected = c_sz * hw;
  if (packed.size() != expected) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "TransposePackedLatentToNchw expected %zu elements for (%d, %d, %d), "
        "got %zu.",
        expected, channels, grid_h, grid_w, packed.size()));
  }

  std::vector<float> nchw(expected);
  for (size_t h = 0; h < h_sz; ++h) {
    for (size_t w = 0; w < w_sz; ++w) {
      const size_t token_base = (h * w_sz + w) * c_sz;
      const size_t spatial_idx = h * w_sz + w;
      for (size_t c = 0; c < c_sz; ++c) {
        nchw[c * hw + spatial_idx] = packed[token_base + c];
      }
    }
  }
  return nchw;
}

absl::StatusOr<std::string> SerializeNpyV1Float32(
    absl::Span<const int64_t> shape, absl::Span<const float> data) {
  ABSL_ASSIGN_OR_RETURN(
      const size_t expected_elements,
      CheckedShapeElementCount(shape, "SerializeNpyV1Float32"));
  if (data.size() != expected_elements) {
    return absl::InvalidArgumentError(absl::StrFormat(
        "SerializeNpyV1Float32: expected %zu elements for shape (%s), got %zu.",
        expected_elements, absl::StrJoin(shape, ", "), data.size()));
  }

  std::string shape_str = "(";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) {
      shape_str.append(", ");
    }
    absl::StrAppend(&shape_str, shape[i]);
  }
  if (shape.size() == 1) {
    shape_str.push_back(',');
  }
  shape_str.push_back(')');

  std::string dict = absl::StrCat(
      "{'descr': '<f4', 'fortran_order': False, 'shape': ", shape_str, ", }");
  // Pad header so preamble (10 bytes) + dict + '\n' is 64-byte aligned.
  constexpr size_t kPreambleLen = 10;
  const size_t unpadded = kPreambleLen + dict.size() + 1;
  const size_t pad = (64 - (unpadded % 64)) % 64;
  dict.append(pad, ' ');
  dict.push_back('\n');
  if (dict.size() > std::numeric_limits<uint16_t>::max()) {
    return absl::InvalidArgumentError(
        "SerializeNpyV1Float32: header exceeds NPY v1.0 65535-byte limit.");
  }

  const size_t payload_bytes = data.size() * sizeof(float);
  std::string out;
  out.reserve(kPreambleLen + dict.size() + payload_bytes);
  out.append(kNpyMagic.data(), kNpyMagic.size());
  out.push_back(static_cast<char>(1));
  out.push_back(static_cast<char>(0));
  const uint16_t header_len = static_cast<uint16_t>(dict.size());
  out.push_back(static_cast<char>(header_len & 0xFF));
  out.push_back(static_cast<char>((header_len >> 8) & 0xFF));
  out.append(dict);

  const size_t offset = out.size();
  out.resize(offset + payload_bytes);
  uint8_t* dst = reinterpret_cast<uint8_t*>(out.data() + offset);
  for (size_t i = 0; i < data.size(); ++i) {
    uint32_t bits = 0;
    std::memcpy(&bits, &data[i], sizeof(bits));
    dst[i * 4 + 0] = static_cast<uint8_t>(bits & 0xFF);
    dst[i * 4 + 1] = static_cast<uint8_t>((bits >> 8) & 0xFF);
    dst[i * 4 + 2] = static_cast<uint8_t>((bits >> 16) & 0xFF);
    dst[i * 4 + 3] = static_cast<uint8_t>((bits >> 24) & 0xFF);
  }
  return out;
}

absl::Status WriteNpyV1Float32File(absl::string_view path,
                                   absl::Span<const int64_t> shape,
                                   absl::Span<const float> data) {
  if (path.empty()) {
    return absl::InvalidArgumentError("NPY output path must not be empty.");
  }
  ABSL_ASSIGN_OR_RETURN(const std::string bytes,
                        SerializeNpyV1Float32(shape, data));
  std::ofstream file(std::string(path), std::ios::binary | std::ios::trunc);
  if (!file.is_open()) {
    return absl::InternalError(
        absl::StrCat("Failed to open NPY file for writing: ", path));
  }
  file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  file.flush();
  if (!file.good()) {
    return absl::InternalError(
        absl::StrCat("Failed while writing NPY file: ", path));
  }
  return absl::OkStatus();
}

}  // namespace litert::omni
