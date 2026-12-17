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

#include "runtime/components/checkpoint/model_identity.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "absl/crc/crc32c.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "runtime/proto/checkpoint_manifest.pb.h"
#include "runtime/util/memory_mapped_file.h"
#include "runtime/util/scoped_file.h"

namespace litert::lm {
namespace {

using ModelIdentity = proto::CheckpointManifest::ModelIdentity;

// The constants of ModelIdentity::SCHEME_SAMPLED_BLOCKS_V1. They are part of
// the checkpoint file format: changing one needs a new scheme.
//
// Files up to this size are covered in full.
constexpr uint64_t kWholeFileLimitBytes = 128 * 1024;
// The size of the sample at the start of larger files. It covers the header of
// a LiteRT-LM file.
constexpr uint64_t kPrefixBytes = 16 * 1024;
// The number and size of the blocks that are sampled across larger files.
constexpr uint64_t kNumBlocks = 16;
constexpr uint64_t kBlockBytes = 4 * 1024;

// The bytes [begin, end) of a model.
struct ByteRange {
  uint64_t begin;
  uint64_t end;
};

// Returns the ranges of a model of `model_size` bytes that
// SCHEME_SAMPLED_BLOCKS_V1 covers, in the order in which their bytes go into
// the checksum. No range is empty.
std::vector<ByteRange> SampledRanges(uint64_t model_size) {
  if (model_size == 0) {
    return {};
  }
  if (model_size <= kWholeFileLimitBytes) {
    return {{.begin = 0, .end = model_size}};
  }
  std::vector<ByteRange> ranges = {{.begin = 0, .end = kPrefixBytes}};
  // The blocks start at multiples of `stride`, except for the last one, which
  // ends at the end of the model.
  const uint64_t last_block_offset = model_size - kBlockBytes;
  const uint64_t stride = last_block_offset / kNumBlocks;
  for (uint64_t i = 1; i <= kNumBlocks; ++i) {
    const uint64_t block_offset =
        i == kNumBlocks ? last_block_offset : i * stride;
    ranges.push_back(
        {.begin = block_offset, .end = block_offset + kBlockBytes});
  }
  return ranges;
}

// Returns the identity of a model of `model_size` bytes whose sampled bytes
// have the checksum `crc`.
ModelIdentity MakeSampledIdentity(uint64_t model_size, absl::crc32c_t crc) {
  ModelIdentity identity;
  identity.set_scheme(ModelIdentity::SCHEME_SAMPLED_BLOCKS_V1);
  identity.set_size_bytes(model_size);
  identity.set_content_crc32c(static_cast<uint32_t>(crc));
  return identity;
}

}  // namespace

absl::StatusOr<ModelIdentity> ComputeModelIdentity(
    const ScopedFile& model_file) {
  if (!model_file.IsValid()) {
    return absl::InvalidArgumentError(
        "Cannot identify a model file that is closed.");
  }
  ABSL_ASSIGN_OR_RETURN(const size_t file_size, model_file.GetSize());
  absl::crc32c_t crc = absl::crc32c_t{0};
  for (const ByteRange& range : SampledRanges(file_size)) {
    // The range has bytes; a mapping of no bytes would stand for the rest of
    // the file.
    ABSL_ASSIGN_OR_RETURN(
        const std::unique_ptr<MemoryMappedFile> mapping,
        MemoryMappedFile::Create(model_file.file(), range.begin,
                                 range.end - range.begin, /*key=*/"",
                                 MemoryMappedFile::Access::kRead));
    crc = absl::ExtendCrc32c(
        crc, absl::string_view(static_cast<const char*>(mapping->data()),
                               static_cast<size_t>(mapping->length())));
  }
  return MakeSampledIdentity(file_size, crc);
}

ModelIdentity ComputeModelIdentityFromBuffer(absl::string_view model_buffer) {
  absl::crc32c_t crc = absl::crc32c_t{0};
  for (const ByteRange& range : SampledRanges(model_buffer.size())) {
    crc = absl::ExtendCrc32c(
        crc, model_buffer.substr(static_cast<size_t>(range.begin),
                                 static_cast<size_t>(range.end - range.begin)));
  }
  return MakeSampledIdentity(model_buffer.size(), crc);
}

bool IsSameModel(const ModelIdentity& a, const ModelIdentity& b) {
  // Only the schemes that this code knows are compared: an identity with a
  // scheme from a later version of the runtime can hold what identifies the
  // model in a field that is not compared here.
  const bool is_known_scheme =
      a.scheme() == ModelIdentity::SCHEME_SAMPLED_BLOCKS_V1 ||
      a.scheme() == ModelIdentity::SCHEME_LITERTLM_HEADER_V1;
  return is_known_scheme && a.scheme() == b.scheme() &&
         a.size_bytes() == b.size_bytes() &&
         a.content_crc32c() == b.content_crc32c();
}

}  // namespace litert::lm
