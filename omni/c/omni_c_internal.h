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

#ifndef THIRD_PARTY_ODML_LITERT_LM_OMNI_C_OMNI_C_INTERNAL_H_
#define THIRD_PARTY_ODML_LITERT_LM_OMNI_C_OMNI_C_INTERNAL_H_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "omni/base/io_types.h"
#include "omni/c/error_reporter.h"
#include "omni/c/output.h"
#include "omni/omni_engine.h"
#include "omni/omni_session.h"

namespace litert::omni::c {

static_assert(sizeof(int) >= sizeof(int32_t),
              "LiteRT-Omni C API assumes int is at least 32 bits.");

// Parses a serialized protobuf buffer into `ProtoT`, validating NULL/size
// contracts and guarding against `int` narrowing overflow before calling
// `ParseFromArray`.
template <typename ProtoT>
absl::StatusOr<ProtoT> ParseProtoBytes(const uint8_t* data, size_t size,
                                       absl::string_view name) {
  if (data == nullptr && size > 0) {
    return absl::InvalidArgumentError(
        absl::StrFormat("%s must not be NULL when size > 0.", name));
  }
  if (size > static_cast<size_t>(std::numeric_limits<int>::max())) {
    return absl::OutOfRangeError(absl::StrFormat(
        "%s size (%zu) exceeds maximum protobuf size.", name, size));
  }
  ProtoT proto;
  if (size == 0) {
    return proto;
  }
  if (!proto.ParseFromArray(data, static_cast<int>(size))) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Failed to parse serialized %s protobuf.", name));
  }
  return proto;
}

// Validates that `value > 0`, returning `kLiteRtOmniStatusInvalidArgument`
// (and recording the calling thread's last error) otherwise.
LiteRtOmniStatusCode ValidatePositiveInt32(int32_t value,
                                           absl::string_view name);

}  // namespace litert::omni::c

// Backing struct for opaque `LiteRtOmniEngine*`, holding a shared reference to
// the C++ `OmniEngine` (so sessions can outlive the C engine handle) and its
// cached null-terminated model name.
struct LiteRtOmniEngine {
  std::shared_ptr<litert::omni::OmniEngine> engine;
  std::string model_name;
};

// Backing struct for opaque `LiteRtOmniInputSource*`, owning a
// `litert::omni::PushInputSource` until bound to a session and tracking the
// bound session weakly so pushes/resets after session deletion safely return
// `kLiteRtOmniStatusFailedPrecondition` instead of dangling.
struct LiteRtOmniInputSource {
  std::unique_ptr<litert::omni::PushInputSource> owned_source;
  litert::omni::PushInputSource* source = nullptr;
  // Liveness observer ONLY: callers must only check `expired()` and NEVER call
  // `lock()`, so `LiteRtOmniSession` remains the sole strong owner of
  // `OmniSession`.
  std::weak_ptr<litert::omni::OmniSession> bound_session;
};

// Backing struct for opaque `LiteRtOmniOutput*`, storing the multimodal output
// variant and eagerly serialized `OmniAudioOutputMetadata` or
// `OmniImageOutputMetadata` bytes (empty for non-audio/image variants).
struct LiteRtOmniOutput {
  litert::omni::Output output;
  std::string serialized_metadata;
};

// Stack-allocated backing struct for borrowed `const LiteRtOmniStreamChunk*`
// passed into `LiteRtOmniStreamCallback`.
struct LiteRtOmniStreamChunk {
  const LiteRtOmniOutput* output = nullptr;
  bool is_final = false;
  const char* error_message = nullptr;
  LiteRtOmniStatusCode status_code = kLiteRtOmniStatusOk;
};

// Backing struct for opaque `LiteRtOmniSession*`, retaining the parent
// `OmniEngine` and the C++ `OmniSession`.
struct LiteRtOmniSession {
  // Keep `engine` declared before `session` so C++ destroys `session`
  // before the engine's ThreadPool and model resources. `LiteRtOmniSession` is
  // the sole strong owner of `session` (`LiteRtOmniInputSource::bound_session`
  // only observes `expired()`), guaranteeing `~OmniSession()` always runs
  // synchronously inside `litert_omni_session_delete` and before `engine`.
  std::shared_ptr<litert::omni::OmniEngine> engine;
  std::shared_ptr<litert::omni::OmniSession> session;
};

namespace litert::omni::c {

// Constructs an immutable `LiteRtOmniOutput`, eagerly serializing any audio or
// image output metadata protobuf so `const LiteRtOmniOutput*` getters require
// no synchronization.
LiteRtOmniOutput MakeOmniOutput(litert::omni::Output output);

}  // namespace litert::omni::c

#endif  // THIRD_PARTY_ODML_LITERT_LM_OMNI_C_OMNI_C_INTERNAL_H_
