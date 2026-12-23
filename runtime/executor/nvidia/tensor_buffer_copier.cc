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

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "litert/cc/litert_element_type.h"  // from @litert
#include "litert/cc/litert_macros.h"  // from @litert
#include "litert/cc/litert_tensor_buffer.h"  // from @litert
#include "runtime/util/status_macros.h"

namespace litert::lm::nvidia {
namespace {

// One underlying buffer of a `Copy()` call, which several `TensorBuffer`
// objects of the call may refer to.
struct BufferUse {
  // One of the call's objects of the buffer. Not owned.
  TensorBuffer* buffer = nullptr;
  size_t packed_size = 0;
  ElementType element_type = ElementType::None;
  // The bytes of one element; 1 for types without a whole number of bytes.
  size_t element_size = 1;
  bool is_source = false;
  // The ranges that the call writes; empty if it only reads the buffer.
  std::vector<TensorBufferByteRange> written;
  // The host address while the buffer is locked.
  char* address = nullptr;
};

// The buffers of a `Copy()` call, in the order of their first use.
class BufferUses {
 public:
  // Returns the index of the underlying buffer of `buffer`, added on its first
  // use.
  absl::StatusOr<size_t> IndexOf(TensorBuffer& buffer) {
    const void* key = buffer.Get();
    if (const auto it = index_.find(key); it != index_.end()) {
      return it->second;
    }
    BufferUse use;
    use.buffer = &buffer;
    LITERT_ASSIGN_OR_RETURN(use.packed_size, buffer.PackedSize());
    LITERT_ASSIGN_OR_RETURN(const auto tensor_type, buffer.TensorType());
    use.element_type = tensor_type.ElementType();
    if (const auto byte_width = GetByteWidth(use.element_type);
        byte_width.has_value()) {
      use.element_size = std::max<size_t>(byte_width->NumBytes(), 1);
    }
    const size_t index = uses_.size();
    uses_.push_back(std::move(use));
    index_.emplace(key, index);
    return index;
  }

  std::vector<BufferUse>& uses() { return uses_; }

 private:
  std::vector<BufferUse> uses_;
  absl::flat_hash_map<const void*, size_t> index_;
};

absl::Status InvalidCopy(size_t index, absl::string_view what) {
  return absl::InvalidArgumentError(
      absl::StrCat("Tensor buffer copy ", index, " ", what, "."));
}

bool RangeFits(size_t offset, size_t size, size_t packed_size) {
  return size <= packed_size && offset <= packed_size - size;
}

// A checked entry of a `Copy()` call: indices into the call's buffers.
struct CheckedCopy {
  size_t src = 0;
  size_t src_offset = 0;
  size_t dst = 0;
  size_t dst_offset = 0;
  size_t size = 0;
};

// Checks `copies` as `TensorBufferCopier::Copy()` documents, and collects
// their buffers into `buffers`.
absl::StatusOr<std::vector<CheckedCopy>> CheckCopies(
    absl::Span<const TensorBufferRegionCopy> copies, BufferUses& buffers) {
  std::vector<CheckedCopy> checked;
  checked.reserve(copies.size());
  for (size_t i = 0; i < copies.size(); ++i) {
    const TensorBufferRegionCopy& copy = copies[i];
    if (copy.src == nullptr || copy.dst == nullptr) {
      return InvalidCopy(i, "has no source or no destination");
    }
    if (copy.size == 0) {
      return InvalidCopy(i, "has size 0");
    }
    ABSL_ASSIGN_OR_RETURN(const size_t src, buffers.IndexOf(*copy.src));
    ABSL_ASSIGN_OR_RETURN(const size_t dst, buffers.IndexOf(*copy.dst));
    // The references stay valid: both buffers are in the vector by now.
    const BufferUse& src_use = buffers.uses()[src];
    const BufferUse& dst_use = buffers.uses()[dst];
    if (!RangeFits(copy.src_offset, copy.size, src_use.packed_size)) {
      return InvalidCopy(
          i, absl::StrCat("reads [", copy.src_offset, ", +", copy.size,
                          ") of a source of ", src_use.packed_size, " bytes"));
    }
    if (!RangeFits(copy.dst_offset, copy.size, dst_use.packed_size)) {
      return InvalidCopy(i, absl::StrCat("writes [", copy.dst_offset, ", +",
                                         copy.size, ") of a destination of ",
                                         dst_use.packed_size, " bytes"));
    }
    if (src_use.element_type != dst_use.element_type) {
      return InvalidCopy(i, "is between buffers of different element types");
    }
    const size_t element_size = src_use.element_size;
    if (copy.src_offset % element_size != 0 ||
        copy.dst_offset % element_size != 0 || copy.size % element_size != 0) {
      return InvalidCopy(
          i, absl::StrCat("has an offset or a size that is not a multiple of "
                          "the element size ",
                          element_size));
    }
    if (src == dst && copy.src_offset < copy.dst_offset + copy.size &&
        copy.dst_offset < copy.src_offset + copy.size) {
      return InvalidCopy(i, "copies between overlapping ranges of one buffer");
    }
    checked.push_back(CheckedCopy{.src = src,
                                  .src_offset = copy.src_offset,
                                  .dst = dst,
                                  .dst_offset = copy.dst_offset,
                                  .size = copy.size});
  }
  for (const CheckedCopy& copy : checked) {
    buffers.uses()[copy.src].is_source = true;
    buffers.uses()[copy.dst].written.push_back(TensorBufferByteRange{
        .begin = copy.dst_offset, .end = copy.dst_offset + copy.size});
  }
  return checked;
}

class HostTensorBufferCopier : public TensorBufferCopier {
 public:
  absl::Status Copy(absl::Span<const TensorBufferRegionCopy> copies) override {
    if (copies.empty()) {
      return absl::OkStatus();
    }
    BufferUses buffers;
    ABSL_ASSIGN_OR_RETURN(const std::vector<CheckedCopy> checked,
                          CheckCopies(copies, buffers));
    std::vector<BufferUse>& uses = buffers.uses();

    // Lock every buffer once. The write locks, whose buffers the device does
    // not fill in, come last, so that a failing lock of another kind leaves
    // their buffers alone.
    std::vector<TensorBuffer::LockMode> modes;
    modes.reserve(uses.size());
    for (const BufferUse& use : uses) {
      modes.push_back(
          HostCopyLockMode(use.packed_size, use.is_source, use.written));
    }
    std::vector<TensorBufferScopedLock> locks;
    locks.reserve(uses.size());
    for (const bool write_only : {false, true}) {
      for (size_t i = 0; i < uses.size(); ++i) {
        if ((modes[i] == TensorBuffer::LockMode::kWrite) != write_only) {
          continue;
        }
        LITERT_ASSIGN_OR_RETURN(
            auto lock_and_address,
            TensorBufferScopedLock::Create(*uses[i].buffer, modes[i]));
        uses[i].address = static_cast<char*>(lock_and_address.second);
        locks.push_back(std::move(lock_and_address.first));
      }
    }

    for (const CheckedCopy& copy : checked) {
      std::memcpy(uses[copy.dst].address + copy.dst_offset,
                  uses[copy.src].address + copy.src_offset, copy.size);
    }
    return absl::OkStatus();
  }

  bool stays_on_device() const override { return false; }
};

}  // namespace

absl::Status TensorBufferCopier::BeginDeferred() {
  return absl::FailedPreconditionError(
      "This tensor buffer copier has no deferred runs.");
}

absl::Status TensorBufferCopier::EndDeferred() {
  return absl::FailedPreconditionError(
      "This tensor buffer copier has no deferred runs, so no deferred scope "
      "is open.");
}

absl::Status TensorBufferCopier::FeedTokenEmbedding(const TokenSource& token,
                                                    TensorBuffer& embeddings,
                                                    size_t dst_offset) {
  return absl::UnimplementedError(
      "This tensor buffer copier feeds no token embeddings.");
}

TensorBuffer::LockMode HostCopyLockMode(
    size_t packed_size, bool is_source,
    std::vector<TensorBufferByteRange> written) {
  if (written.empty()) {
    return TensorBuffer::LockMode::kRead;
  }
  if (is_source) {
    return TensorBuffer::LockMode::kReadWrite;
  }
  std::sort(written.begin(), written.end(),
            [](const TensorBufferByteRange& a, const TensorBufferByteRange& b) {
              return a.begin < b.begin;
            });
  // The ranges, in the order of their starts, cover [0, covered) so far.
  size_t covered = 0;
  for (const TensorBufferByteRange& range : written) {
    if (range.begin > covered) {
      return TensorBuffer::LockMode::kReadWrite;
    }
    covered = std::max(covered, range.end);
  }
  return covered >= packed_size ? TensorBuffer::LockMode::kWrite
                                : TensorBuffer::LockMode::kReadWrite;
}

absl::Status CheckTensorBufferRegionCopies(
    absl::Span<const TensorBufferRegionCopy> copies) {
  BufferUses buffers;
  return CheckCopies(copies, buffers).status();
}

std::unique_ptr<TensorBufferCopier> CreateHostTensorBufferCopier() {
  return std::make_unique<HostTensorBufferCopier>();
}

MtpOptIn ParseMtpOptIn(const char* value) {
  if (value == nullptr) {
    return MtpOptIn::kOff;
  }
  const absl::string_view text(value);
  if (text.empty() || text == "0") {
    return MtpOptIn::kOff;
  }
  return text == "1" ? MtpOptIn::kOn : MtpOptIn::kMalformed;
}

bool ReadMtpOptIn(const char* variable,
                  void (*warn)(absl::string_view message)) {
  const char* value = std::getenv(variable);
  const MtpOptIn opt_in = ParseMtpOptIn(value);
  if (opt_in == MtpOptIn::kMalformed && warn != nullptr) {
    warn(absl::StrCat("NVIDIA speculative backend: ", variable, "=", value,
                      " is neither 1 nor 0, and is taken as 0."));
  }
  return opt_in == MtpOptIn::kOn;
}

bool MtpStatsOptedIn(void (*warn)(absl::string_view message)) {
  static const bool opted_in = ReadMtpOptIn("LITERT_NVIDIA_MTP_STATS", warn);
  return opted_in;
}

}  // namespace litert::lm::nvidia
