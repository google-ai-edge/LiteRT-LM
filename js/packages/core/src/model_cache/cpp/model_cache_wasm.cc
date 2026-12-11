// Copyright 2026 Google LLC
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

// A small Wasm module for the LiteRT-LM Web SDK's model cache: it parses the
// section list from a `.litertlm` header and computes SHA-256 incrementally.
// It doesn't depend on the LiteRT-LM engine, so it can be loaded on its own,
// e.g. in a service worker. See model_cache_wasm.d.ts for the JS interface.
//
// The functions use a plain C ABI instead of embind to keep the module small.
// Byte arguments are pointers into the module's heap, allocated by the caller
// with `malloc`. Results that may fail are returned as `malloc`ed JSON strings
// for the caller to free. Functions that allocate return a null pointer if the
// result can't be allocated; other allocation failures abort.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "schema/core/litertlm_header.h"
#include "schema/core/litertlm_section_info.h"
#include "sync/sha256.h"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#define MODEL_CACHE_EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define MODEL_CACHE_EXPORT
#endif

namespace {

using ::litert::lm::schema::kLitertlmHeaderBeginByteOffset;
using ::litert::lm::schema::ParseSectionInfos;
using ::litert::lm::schema::ReadHeaderEndOffset;
using ::litert::lm::schema::SectionInfo;
using ::litert::lm::sync::Sha256Hasher;

// The largest integer that a JS number holds exactly
// (`Number.MAX_SAFE_INTEGER`). Offsets are returned as JSON numbers, so larger
// ones are rejected instead of being rounded.
constexpr uint64_t kMaxSafeInteger = (uint64_t{1} << 53) - 1;

// Appends `value` to `out` as a JSON string.
void AppendJsonString(std::string& out, absl::string_view value) {
  out.push_back('"');
  for (char c : value) {
    switch (c) {
      case '"':
        out.append("\\\"");
        break;
      case '\\':
        out.append("\\\\");
        break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          static constexpr char kHex[] = "0123456789abcdef";
          out.append("\\u00");
          out.push_back(kHex[(c >> 4) & 0xf]);
          out.push_back(kHex[c & 0xf]);
        } else {
          out.push_back(c);
        }
    }
  }
  out.push_back('"');
}

// Returns a copy of `json` allocated with `malloc`, for the caller to free, or
// a null pointer if it runs out of memory.
char* ToMallocString(const std::string& json) {
  char* result = static_cast<char*>(std::malloc(json.size() + 1));
  if (result == nullptr) return nullptr;
  std::memcpy(result, json.data(), json.size());
  result[json.size()] = '\0';
  return result;
}

char* ErrorJson(absl::string_view message) {
  std::string json = "{\"error\":";
  AppendJsonString(json, message);
  json.push_back('}');
  return ToMallocString(json);
}

absl::string_view ToStringView(const uint8_t* data, size_t length) {
  return absl::string_view(reinterpret_cast<const char*>(data), length);
}

}  // namespace

extern "C" {

// Returns how many bytes at the start of a `.litertlm` file
// `litertlm_read_header_end_offset` needs.
MODEL_CACHE_EXPORT size_t litertlm_header_prefix_size() {
  return kLitertlmHeaderBeginByteOffset;
}

// Reads the header end offset from the start of a `.litertlm` file. Returns
// `{"headerEndOffset": n}` or `{"error": "..."}`.
MODEL_CACHE_EXPORT char* litertlm_read_header_end_offset(const uint8_t* data,
                                                         size_t length) {
  absl::StatusOr<uint64_t> offset =
      ReadHeaderEndOffset(ToStringView(data, length));
  if (!offset.ok()) return ErrorJson(offset.status().message());
  if (*offset > kMaxSafeInteger) {
    return ErrorJson(absl::StrCat("Header end offset ", *offset,
                                  " is larger than Number.MAX_SAFE_INTEGER"));
  }
  return ToMallocString(absl::StrCat("{\"headerEndOffset\":", *offset, "}"));
}

// Parses the sections listed in a `.litertlm` header. Returns
// `{"sections": [...]}`, in header order, or `{"error": "..."}`.
MODEL_CACHE_EXPORT char* litertlm_parse_sections(const uint8_t* data,
                                                 size_t length) {
  absl::StatusOr<std::vector<SectionInfo>> sections =
      ParseSectionInfos(ToStringView(data, length));
  if (!sections.ok()) return ErrorJson(sections.status().message());
  std::string json = "{\"sections\":[";
  for (size_t i = 0; i < sections->size(); ++i) {
    const SectionInfo& section = (*sections)[i];
    if (section.end_offset > kMaxSafeInteger) {
      return ErrorJson(absl::StrCat("Section ", section.index, " ends at ",
                                    section.end_offset,
                                    ", which is larger than "
                                    "Number.MAX_SAFE_INTEGER"));
    }
    if (i > 0) json.push_back(',');
    absl::StrAppend(&json, "{\"index\":", section.index,
                    ",\"dataType\":", static_cast<int>(section.data_type),
                    ",\"modelType\":");
    AppendJsonString(json, section.model_type);
    json.append(",\"sha256\":");
    AppendJsonString(json, section.sha256);
    absl::StrAppend(&json, ",\"beginOffset\":", section.begin_offset,
                    ",\"endOffset\":", section.end_offset, "}");
  }
  json.append("]}");
  return ToMallocString(json);
}

// Returns a new incremental SHA-256 hasher, or a null pointer if it runs out of
// memory. Free it with `litertlm_sha256_finish` or `litertlm_sha256_delete`.
MODEL_CACHE_EXPORT Sha256Hasher* litertlm_sha256_create() {
  return new (std::nothrow) Sha256Hasher();
}

// Hashes `length` bytes at `data` after the bytes passed to earlier calls.
MODEL_CACHE_EXPORT void litertlm_sha256_update(Sha256Hasher* hasher,
                                               const uint8_t* data,
                                               size_t length) {
  hasher->Update(data, length);
}

// Writes the lowercase hex digest and a NUL to `out`, which must hold 65
// bytes, and deletes the hasher.
MODEL_CACHE_EXPORT void litertlm_sha256_finish(Sha256Hasher* hasher,
                                               char* out) {
  const std::string hex = hasher->FinalHex();
  std::memcpy(out, hex.data(), hex.size());
  out[hex.size()] = '\0';
  delete hasher;
}

// Deletes the hasher without computing the digest.
MODEL_CACHE_EXPORT void litertlm_sha256_delete(Sha256Hasher* hasher) {
  delete hasher;
}

}  // extern "C"
