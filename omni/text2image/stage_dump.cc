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

#include "omni/text2image/stage_dump.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT
#include <string>
#include <system_error>  // NOLINT
#include <vector>

#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/strings/ascii.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_ranked_tensor_type.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "omni/utils/npy_reader.h"

namespace litert::omni::text2image {
namespace {

bool IsAllowedStageDumpChar(unsigned char c) {
  return absl::ascii_isalnum(c) || c == '_' || c == '.' || c == '-';
}

}  // namespace

std::string SanitizeStageDumpOutputName(absl::string_view name) {
  std::string out;
  out.reserve(name.size());
  for (unsigned char c : name) {
    out.push_back(IsAllowedStageDumpChar(c) ? static_cast<char>(c) : '_');
  }
  return out;
}

StageDumpContext::StageDumpContext(absl::string_view root_dir, int image_index)
    : image_dir_((std::filesystem::path(std::string(root_dir)) /
                  absl::StrFormat("img%03d", image_index))
                     .string()) {}

absl::Status StageDumpContext::EnsureImageDirCreated() {
  if (dir_created_) {
    return absl::OkStatus();
  }
  std::error_code ec;
  std::filesystem::create_directories(image_dir_, ec);
  if (ec) {
    return absl::InternalError(
        absl::StrCat("Failed to create stage dump directory '", image_dir_,
                     "': ", ec.message()));
  }
  dir_created_ = true;
  return absl::OkStatus();
}

absl::Status StageDumpContext::DumpInitLatent(
    absl::Span<const float> packed_latents, int tokens, int packed_ch) {
  ABSL_RETURN_IF_ERROR(EnsureImageDirCreated());
  const std::vector<int64_t> shape = {1, static_cast<int64_t>(tokens),
                                      static_cast<int64_t>(packed_ch)};
  const std::string path =
      (std::filesystem::path(image_dir_) / "init_latent.npy").string();
  return WriteNpyV1Float32File(path, shape, packed_latents);
}

absl::Status StageDumpContext::DumpGraphOutputs(
    absl::string_view resource_name, absl::Span<const std::string> output_names,
    absl::Span<TensorBuffer> output_buffers) {
  ABSL_RETURN_IF_ERROR(EnsureImageDirCreated());
  const int inv = next_invocation_++;
  absl::flat_hash_set<std::string> used_names;
  for (size_t i = 0; i < output_buffers.size(); ++i) {
    std::string raw_name = (i < output_names.size() && !output_names[i].empty())
                               ? output_names[i]
                               : absl::StrCat("output_", i);
    std::string sanitized = SanitizeStageDumpOutputName(raw_name);
    if (sanitized.empty()) {
      sanitized = absl::StrCat("output_", i);
    }
    if (!used_names.insert(sanitized).second) {
      const std::string base = sanitized;
      size_t suffix = i;
      do {
        sanitized = absl::StrCat(base, "_", suffix);
        ++suffix;
      } while (!used_names.insert(sanitized).second);
    }

    LITERT_ASSIGN_OR_RETURN(const RankedTensorType tensor_type,
                            output_buffers[i].TensorType());
    if (tensor_type.ElementType() != ElementType::Float32) {
      return absl::InvalidArgumentError(absl::StrFormat(
          "Stage dump for '%s' output '%s' expected Float32 tensor.",
          resource_name, sanitized));
    }
    const auto dims = tensor_type.Layout().Dimensions();
    std::vector<int64_t> shape;
    shape.reserve(dims.size());
    for (int32_t d : dims) {
      shape.push_back(static_cast<int64_t>(d));
    }
    LITERT_ASSIGN_OR_RETURN(const size_t num_elements,
                            tensor_type.Layout().NumElements());
    std::vector<float> host_values(num_elements, 0.0f);
    LITERT_RETURN_IF_ERROR(
        output_buffers[i].Read<float>(absl::MakeSpan(host_values)));
    const std::string filename =
        absl::StrFormat("%03d_%s__%s.npy", inv, resource_name, sanitized);
    const std::string path =
        (std::filesystem::path(image_dir_) / filename).string();
    ABSL_RETURN_IF_ERROR(WriteNpyV1Float32File(path, shape, host_values));
  }
  return absl::OkStatus();
}

}  // namespace litert::omni::text2image
