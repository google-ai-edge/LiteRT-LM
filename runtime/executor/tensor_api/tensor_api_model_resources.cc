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

#include "runtime/executor/tensor_api/tensor_api_model_resources.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <process.h>
#include <windows.h>

#include <atomic>
#include <limits>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>  // NOLINT: Required for cache file metadata and rename.
#include <memory>
#include <optional>
#include <string>
#include <system_error>  // NOLINT: Required for std::error_code.
#include <utility>

#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/memory/memory.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "nlohmann/json.hpp"  // from @nlohmann_json
#include "tensor/models/common/gguf_metadata.h"  // from @litert
#include "runtime/components/model_resources.h"
#include "runtime/components/model_resources_hf_dir.h"
#include "runtime/components/prompt_template.h"
#include "runtime/executor/executor_backend_registry.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/proto/llm_metadata.pb.h"
#include "runtime/proto/token.pb.h"
#include "runtime/util/file_util.h"
#include "support/tokenizer/huggingface_tokenizer.h"
#ifdef ENABLE_SENTENCEPIECE_TOKENIZER
#include "support/tokenizer/sentencepiece_tokenizer.h"
#endif  // ENABLE_SENTENCEPIECE_TOKENIZER

namespace litert::lm {
namespace {

namespace tensor_api = ::litert::tensor::models::common;
using ::nlohmann::json;

// Upper bound of the default context length (`LlmMetadata::max_num_tokens`):
// checkpoints advertise up to 262,144 positions, and `TensorApiLlmExecutor`
// allocates the decoder state (KV caches) for the configured context up front.
constexpr int kMaxNumTokens = 4096;

// Renders a short conversation with `chat_template`: LiteRT-LM's Jinja lacks
// some of the Python methods that Hugging Face templates call, like `dict.get`.
absl::Status CheckChatTemplate(absl::string_view chat_template) {
  const auto message = [](absl::string_view role, absl::string_view text) {
    return json{{"role", role},
                {"content", json::array({{{"type", "text"}, {"text", text}}})}};
  };
  PromptTemplateInput input;
  input.messages =
      json::array({message("system", "Be brief."), message("user", "Hi"),
                   message("assistant", "Hello"), message("user", "Bye")});
  input.add_generation_prompt = true;
  return PromptTemplate(chat_template).Apply(input).status();
}

absl::StatusOr<std::string> ResolveModelType(
    absl::string_view gguf_path, const tensor_api::GgufChatMetadata& meta) {
  if (!meta.model_type.empty()) {
    return meta.model_type;
  }
  ABSL_ASSIGN_OR_RETURN(const std::string config_str,
                        tensor_api::SynthesizeHfConfigJsonFromGguf(gguf_path));
  const json config =
      json::parse(config_str, /*cb=*/nullptr, /*allow_exceptions=*/false);
  if (!config.is_object()) {
    return absl::InvalidArgumentError(
        "Synthesized config.json from GGUF is not a JSON object.");
  }
  if (const auto it = config.find("model_type");
      it != config.end() && it->is_string() &&
      !it->get_ref<const std::string&>().empty()) {
    return it->get<std::string>();
  }
  if (const auto text_it = config.find("text_config");
      text_it != config.end() && text_it->is_object()) {
    if (const auto mt_it = text_it->find("model_type");
        mt_it != mt_it->end() && mt_it->is_string() &&
        !mt_it->get_ref<const std::string&>().empty()) {
      return mt_it->get<std::string>();
    }
  }
  return absl::InvalidArgumentError(
      "Cannot determine model_type from GGUF header.");
}

proto::LlmMetadata BuildLlmMetadata(absl::string_view gguf_path,
                                    absl::string_view model_type,
                                    const tensor_api::GgufChatMetadata& meta) {
  proto::LlmMetadata metadata;
  if (meta.add_bos_token) {
    if (!meta.bos_token_str.empty()) {
      metadata.mutable_start_token()->set_token_str(meta.bos_token_str);
    } else if (meta.bos_token_id >= 0) {
      metadata.mutable_start_token()->mutable_token_ids()->add_ids(
          meta.bos_token_id);
    }
  }

  absl::flat_hash_set<int> seen_eos_ids;
  for (const int id : meta.eos_token_ids) {
    if (seen_eos_ids.insert(id).second) {
      metadata.add_stop_tokens()->mutable_token_ids()->add_ids(id);
    }
  }
  if (!meta.eos_token_str.empty()) {
    metadata.add_stop_tokens()->set_token_str(meta.eos_token_str);
  }

  metadata.set_max_num_tokens(
      meta.max_position_embeddings > 0
          ? std::min(meta.max_position_embeddings, kMaxNumTokens)
          : kMaxNumTokens);

  if (!meta.chat_template.empty()) {
    TensorApiModelResources::WarnIfChatTemplateUnsupported(gguf_path,
                                                           meta.chat_template);
    metadata.set_jinja_prompt_template(meta.chat_template);
  }
  PopulateLlmMetadataForModelType(model_type, metadata);
  return metadata;
}

#ifdef ENABLE_SENTENCEPIECE_TOKENIZER

bool IsGemma4ModelType(absl::string_view model_type) {
  return model_type == "gemma4" || model_type == "gemma4_text";
}

// Binary envelope for cached synthesized SentencePiece ModelProto files:
//   [0..7]   magic ("LRT_SPM1")
//   [8..15]  source GGUF file size (uint64 LE)
//   [16..23] source GGUF mtime ticks (int64 LE)
//   [24..31] payload byte length (uint64 LE)
//   [32..39] payload FNV-1a 64-bit checksum (uint64 LE)
//   [40..]   serialized sentencepiece::ModelProto bytes
constexpr char kSpmCacheMagic[8] = {'L', 'R', 'T', '_', 'S', 'P', 'M', '1'};
constexpr size_t kSpmCacheHeaderSize = 40;

uint64_t ComputeFnv1a64(absl::string_view data) {
  uint64_t hash = 14695981039346656037ULL;
  for (const unsigned char c : data) {
    hash ^= static_cast<uint64_t>(c);
    hash *= 1099511628211ULL;
  }
  return hash;
}

void WriteU64Le(char* dst, uint64_t val) {
  for (int i = 0; i < 8; ++i) {
    dst[i] = static_cast<char>((val >> (i * 8)) & 0xFF);
  }
}

uint64_t ReadU64Le(const char* src) {
  uint64_t val = 0;
  for (int i = 0; i < 8; ++i) {
    val |= static_cast<uint64_t>(static_cast<unsigned char>(src[i])) << (i * 8);
  }
  return val;
}

struct SourceFingerprint {
  uint64_t file_size = 0;
  int64_t mtime_ticks = 0;
#if !defined(_WIN32)
  uid_t owner_uid = 0;
  bool has_owner_uid = false;
#endif
};

std::optional<SourceFingerprint> GetSourceFingerprint(
    absl::string_view gguf_path) {
  std::error_code size_ec;
  std::error_code mtime_ec;
  const std::string path_str(gguf_path);
  const std::filesystem::path p{path_str};
  const std::uintmax_t size = std::filesystem::file_size(p, size_ec);
  const auto mtime = std::filesystem::last_write_time(p, mtime_ec);
  if (size_ec || mtime_ec) {
    return std::nullopt;
  }
  SourceFingerprint fp{
      .file_size = static_cast<uint64_t>(size),
      .mtime_ticks = static_cast<int64_t>(mtime.time_since_epoch().count()),
  };
#if !defined(_WIN32)
  struct stat src_st{};
  if (stat(path_str.c_str(), &src_st) == 0) {
    fp.owner_uid = src_st.st_uid;
    fp.has_owner_uid = true;
  }
#endif
  return fp;
}

constexpr size_t kMaxSpmCacheBytes = 128 * 1024 * 1024;

bool IsCacheParentWritable(absl::string_view cache_path) {
  std::filesystem::path dir =
      std::filesystem::path(std::string(cache_path)).parent_path();
  if (dir.empty()) {
    dir = ".";
  }
  std::error_code ec;
  while (!std::filesystem::exists(dir, ec)) {
    if (ec) return false;
    const std::filesystem::path next = dir.parent_path();
    if (next == dir) return false;
    if (next.empty()) {
      if (dir == ".") return false;
      dir = ".";
      continue;
    }
    dir = next;
  }
  if (ec || dir.empty()) return false;
  if (!IsDirectoryWritable(dir.string())) return false;
#if !defined(_WIN32)
  // Verify the filesystem honors `0600` (no group/world write bits). On
  // filesystems such as Android `/sdcard` (FUSE/sdcardfs `0660`) or FAT/exFAT,
  // `TryLoadCachedSentencePieceTokenizer` rejects group/world-writable files,
  // so bail out before paying for cold synthesis and repeated disk writes.
  std::string probe_path = (dir / ".litert_spm_cache_probe.XXXXXX").string();
  const int probe_fd = mkstemp(probe_path.data());
  if (probe_fd < 0) return false;
  fcntl(probe_fd, F_SETFD, FD_CLOEXEC);
  struct stat probe_st{};
  const bool mode_ok = fstat(probe_fd, &probe_st) == 0 &&
                       (probe_st.st_mode & (S_IWGRP | S_IWOTH)) == 0;
  close(probe_fd);
  unlink(probe_path.c_str());
  return mode_ok;
#else
  return true;
#endif
}

#if !defined(_WIN32)
bool WriteAllFd(int fd, const char* data, size_t size) {
  size_t written = 0;
  while (written < size) {
    const ssize_t n = write(fd, data + written, size - written);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    written += static_cast<size_t>(n);
  }
  return true;
}
#else
bool WriteAllHandle(HANDLE handle, const char* data, size_t size) {
  size_t written = 0;
  while (written < size) {
    const DWORD chunk = static_cast<DWORD>(
        std::min<size_t>(size - written, std::numeric_limits<DWORD>::max()));
    DWORD n = 0;
    if (!WriteFile(handle, data + written, chunk, &n,
                   /*lpOverlapped=*/nullptr) ||
        n == 0) {
      return false;
    }
    written += n;
  }
  return true;
}
#endif

absl::StatusOr<std::unique_ptr<Tokenizer>> TryLoadCachedSentencePieceTokenizer(
    absl::string_view cache_path, const SourceFingerprint& expected) {
  std::string buffer;
  const std::string path_str(cache_path);
#if defined(_WIN32)
  // Validates and reads through a single handle that doesn't follow reparse
  // points (symlinks, junctions), like the POSIX `O_NOFOLLOW` branch below.
  const HANDLE handle =
      CreateFileA(path_str.c_str(), GENERIC_READ, FILE_SHARE_READ,
                  /*lpSecurityAttributes=*/nullptr, OPEN_EXISTING,
                  FILE_FLAG_OPEN_REPARSE_POINT, /*hTemplateFile=*/nullptr);
  if (handle == INVALID_HANDLE_VALUE) {
    const DWORD err = GetLastError();
    if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) {
      return absl::NotFoundError("Tokenizer cache file does not exist.");
    }
    return absl::InternalError("Failed to open tokenizer cache file.");
  }
  struct ScopedHandle {
    HANDLE handle;
    ~ScopedHandle() { CloseHandle(handle); }
  } scoped_handle{handle};
  FILE_BASIC_INFO basic_info{};
  if (GetFileType(handle) != FILE_TYPE_DISK ||
      !GetFileInformationByHandleEx(handle, FileBasicInfo, &basic_info,
                                    sizeof(basic_info)) ||
      (basic_info.FileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
    return absl::InvalidArgumentError(
        "Tokenizer cache path is not a regular file.");
  }
  if ((basic_info.FileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0) {
    return absl::InvalidArgumentError(
        "Tokenizer cache path is a symbolic link or reparse point.");
  }
  LARGE_INTEGER file_size;
  if (!GetFileSizeEx(handle, &file_size) || file_size.QuadPart < 0) {
    return absl::InternalError("Failed to stat tokenizer cache file.");
  }
  if (static_cast<uint64_t>(file_size.QuadPart) <= kSpmCacheHeaderSize) {
    return absl::DataLossError("Tokenizer cache file is truncated.");
  }
  if (static_cast<uint64_t>(file_size.QuadPart) > kMaxSpmCacheBytes) {
    return absl::DataLossError("Tokenizer cache file exceeds size limit.");
  }
  const size_t total_bytes = static_cast<size_t>(file_size.QuadPart);
  buffer.resize(total_bytes);
  size_t read_offset = 0;
  while (read_offset < total_bytes) {
    // `total_bytes <= kMaxSpmCacheBytes` fits in a `DWORD`.
    DWORD n = 0;
    if (!ReadFile(handle, buffer.data() + read_offset,
                  static_cast<DWORD>(total_bytes - read_offset), &n,
                  /*lpOverlapped=*/nullptr)) {
      return absl::InternalError("Failed to read tokenizer cache file.");
    }
    if (n == 0) {
      return absl::DataLossError("Tokenizer cache file truncated during read.");
    }
    read_offset += n;
  }
#else
  const int fd =
      open(path_str.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
  if (fd < 0) {
    if (errno == ENOENT) {
      return absl::NotFoundError("Tokenizer cache file does not exist.");
    }
    if (errno == ELOOP) {
      return absl::InvalidArgumentError(
          "Tokenizer cache path is a symbolic link.");
    }
    return absl::InternalError("Failed to open tokenizer cache file.");
  }
  struct ScopedFd {
    int fd = -1;
    ~ScopedFd() {
      if (fd >= 0) close(fd);
    }
  } scoped_fd{fd};
  struct stat st{};
  if (fstat(fd, &st) != 0) {
    return absl::InternalError("Failed to stat tokenizer cache file.");
  }
  if (!S_ISREG(st.st_mode)) {
    return absl::InvalidArgumentError(
        "Tokenizer cache path is not a regular file.");
  }
  if ((st.st_mode & (S_IWGRP | S_IWOTH)) != 0) {
    return absl::PermissionDeniedError(
        "Tokenizer cache file is group- or world-writable.");
  }
  const uid_t euid = geteuid();
  if (st.st_uid != euid &&
      (!expected.has_owner_uid || st.st_uid != expected.owner_uid)) {
    return absl::PermissionDeniedError(
        "Tokenizer cache file is owned by an untrusted user.");
  }
  if (st.st_size <= static_cast<off_t>(kSpmCacheHeaderSize)) {
    return absl::DataLossError("Tokenizer cache file is truncated.");
  }
  if (static_cast<uint64_t>(st.st_size) > kMaxSpmCacheBytes) {
    return absl::DataLossError("Tokenizer cache file exceeds size limit.");
  }
  const size_t total_bytes = static_cast<size_t>(st.st_size);
  buffer.resize(total_bytes);
  size_t read_offset = 0;
  while (read_offset < total_bytes) {
    const ssize_t n =
        read(fd, buffer.data() + read_offset, total_bytes - read_offset);
    if (n < 0) {
      if (errno == EINTR) continue;
      return absl::InternalError("Failed to read tokenizer cache file.");
    }
    if (n == 0) {
      return absl::DataLossError("Tokenizer cache file truncated during read.");
    }
    read_offset += static_cast<size_t>(n);
  }
#endif
  if (std::memcmp(buffer.data(), kSpmCacheMagic, sizeof(kSpmCacheMagic)) != 0) {
    return absl::DataLossError("Tokenizer cache magic mismatch.");
  }
  const uint64_t cached_size = ReadU64Le(buffer.data() + 8);
  const int64_t cached_mtime =
      static_cast<int64_t>(ReadU64Le(buffer.data() + 16));
  const uint64_t payload_size = ReadU64Le(buffer.data() + 24);
  const uint64_t expected_checksum = ReadU64Le(buffer.data() + 32);
  if (cached_size != expected.file_size ||
      cached_mtime != expected.mtime_ticks) {
    return absl::FailedPreconditionError(
        "Tokenizer cache is stale for source GGUF.");
  }
  if (payload_size > total_bytes - kSpmCacheHeaderSize ||
      kSpmCacheHeaderSize + payload_size != total_bytes) {
    return absl::DataLossError("Tokenizer cache payload size mismatch.");
  }
  const absl::string_view payload = absl::string_view(buffer).substr(
      kSpmCacheHeaderSize, static_cast<size_t>(payload_size));
  if (ComputeFnv1a64(payload) != expected_checksum) {
    return absl::DataLossError("Tokenizer cache checksum mismatch.");
  }
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<Tokenizer> tokenizer,
      litert::support::SentencePieceTokenizer::CreateFromBuffer(payload));
  return tokenizer;
}

void WriteCachedSentencePieceProto(absl::string_view cache_path,
                                   const SourceFingerprint& fp,
                                   absl::string_view payload) {
  if (const std::filesystem::path parent =
          std::filesystem::path(std::string(cache_path)).parent_path();
      !parent.empty()) {
    std::error_code mkdir_ec;
    std::filesystem::create_directories(parent, mkdir_ec);
  }

  char header[kSpmCacheHeaderSize];
  std::memcpy(header, kSpmCacheMagic, sizeof(kSpmCacheMagic));
  WriteU64Le(header + 8, fp.file_size);
  WriteU64Le(header + 16, static_cast<uint64_t>(fp.mtime_ticks));
  WriteU64Le(header + 24, static_cast<uint64_t>(payload.size()));
  WriteU64Le(header + 32, ComputeFnv1a64(payload));

#if defined(_WIN32)
  // Like `mkstemp` on POSIX: `CREATE_NEW` fails on any existing entry
  // (including a planted symlink or junction) instead of following or
  // truncating it, so retry with the next unique suffix.
  static std::atomic<uint64_t> tmp_counter{0};
  constexpr int kMaxTmpAttempts = 16;
  std::string tmp_path;
  HANDLE handle = INVALID_HANDLE_VALUE;
  for (int attempt = 0; attempt < kMaxTmpAttempts; ++attempt) {
    const uint64_t suffix = tmp_counter.fetch_add(1, std::memory_order_relaxed);
    tmp_path = absl::StrCat(cache_path, ".tmp.",
                            static_cast<uint64_t>(_getpid()), ".", suffix);
    handle = CreateFileA(tmp_path.c_str(), GENERIC_WRITE, /*dwShareMode=*/0,
                         /*lpSecurityAttributes=*/nullptr, CREATE_NEW,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT,
                         /*hTemplateFile=*/nullptr);
    if (handle != INVALID_HANDLE_VALUE || GetLastError() != ERROR_FILE_EXISTS) {
      break;
    }
  }
  if (handle == INVALID_HANDLE_VALUE) {
    ABSL_LOG(WARNING) << "Could not create temporary tokenizer cache file for: "
                      << cache_path;
    return;
  }
  const bool wrote_ok = WriteAllHandle(handle, header, sizeof(header)) &&
                        WriteAllHandle(handle, payload.data(), payload.size());
  const bool closed_ok = CloseHandle(handle) != 0;
  if (!wrote_ok || !closed_ok) {
    ABSL_LOG(WARNING) << "Failed writing temporary tokenizer cache file: "
                      << tmp_path;
    std::error_code rm_ec;
    std::filesystem::remove(tmp_path, rm_ec);
    return;
  }
  const std::string dst_path(cache_path);
  if (MoveFileExA(tmp_path.c_str(), dst_path.c_str(),
                  MOVEFILE_REPLACE_EXISTING) == 0) {
    ABSL_LOG(WARNING) << "Failed to install tokenizer cache file "
                      << cache_path;
    std::error_code rm_ec;
    std::filesystem::remove(tmp_path, rm_ec);
  }
#else
  std::string tmp_path = absl::StrCat(cache_path, ".tmp.XXXXXX");
  const int fd = mkstemp(tmp_path.data());
  if (fd < 0) {
    ABSL_LOG(WARNING) << "Could not create temporary tokenizer cache file for: "
                      << cache_path;
    return;
  }
  fcntl(fd, F_SETFD, FD_CLOEXEC);
  struct stat tmp_st{};
  if (fstat(fd, &tmp_st) != 0 || (tmp_st.st_mode & (S_IWGRP | S_IWOTH)) != 0) {
    close(fd);
    std::error_code rm_ec;
    std::filesystem::remove(tmp_path, rm_ec);
    ABSL_LOG(WARNING)
        << "Skipping tokenizer cache write; filesystem does not enforce "
           "private file permissions for: "
        << cache_path;
    return;
  }
  const bool wrote_ok = WriteAllFd(fd, header, sizeof(header)) &&
                        WriteAllFd(fd, payload.data(), payload.size());
  const bool closed_ok = (close(fd) == 0);
  if (!wrote_ok || !closed_ok) {
    ABSL_LOG(WARNING) << "Failed writing temporary tokenizer cache file: "
                      << tmp_path;
    std::error_code rm_ec;
    std::filesystem::remove(tmp_path, rm_ec);
    return;
  }

  std::error_code rename_ec;
  const std::string dst_path(cache_path);
  std::filesystem::rename(tmp_path, dst_path, rename_ec);
  if (rename_ec) {
    ABSL_LOG(WARNING) << "Failed to install tokenizer cache file " << cache_path
                      << ": " << rename_ec.message();
    std::error_code rm_ec;
    std::filesystem::remove(tmp_path, rm_ec);
  }
#endif
}

#endif  // ENABLE_SENTENCEPIECE_TOKENIZER

}  // namespace

void TensorApiModelResources::WarnIfChatTemplateUnsupported(
    absl::string_view model_source, absl::string_view chat_template) {
  if (chat_template.empty()) return;
  if (const absl::Status status = CheckChatTemplate(chat_template);
      !status.ok()) {
    ABSL_LOG(WARNING)
        << "LiteRT-LM cannot render the chat template of " << model_source
        << " (" << status
        << "); set another one with "
           "ConversationConfig::Builder::SetOverwritePromptTemplate.";
  }
}

absl::StatusOr<std::unique_ptr<TensorApiModelResources>>
TensorApiModelResources::Create(const ModelAssets& model_assets) {
  ABSL_ASSIGN_OR_RETURN(const absl::string_view path, model_assets.GetPath());
  if (path.empty()) {
    return absl::InvalidArgumentError(
        "TensorApiModelResources requires a .gguf file path.");
  }
  ABSL_ASSIGN_OR_RETURN(const tensor_api::GgufChatMetadata gguf_meta,
                        tensor_api::ReadGgufChatMetadata(path));
  ABSL_ASSIGN_OR_RETURN(std::string model_type,
                        ResolveModelType(path, gguf_meta));
  proto::LlmMetadata llm_metadata =
      BuildLlmMetadata(path, model_type, gguf_meta);
  return absl::WrapUnique(new TensorApiModelResources(
      std::string(path), std::move(model_type), std::move(llm_metadata)));
}

TensorApiModelResources::TensorApiModelResources(
    std::string gguf_path, std::string model_type,
    proto::LlmMetadata llm_metadata)
    : gguf_path_(std::move(gguf_path)),
      model_type_(std::move(model_type)),
      tokenizer_cache_path_(gguf_path_.empty()
                                ? std::string()
                                : absl::StrCat(gguf_path_, ".spm.cache")),
      llm_metadata_(std::move(llm_metadata)) {}

absl::StatusOr<std::unique_ptr<Tokenizer>>
TensorApiModelResources::GetTokenizer() {
#ifdef ENABLE_SENTENCEPIECE_TOKENIZER
  if (IsGemma4ModelType(model_type_)) {
    const std::optional<SourceFingerprint> fp =
        !tokenizer_cache_path_.empty() ? GetSourceFingerprint(gguf_path_)
                                       : std::nullopt;
    if (fp.has_value()) {
      absl::StatusOr<std::unique_ptr<Tokenizer>> cached =
          TryLoadCachedSentencePieceTokenizer(tokenizer_cache_path_, *fp);
      if (cached.ok()) {
        ABSL_LOG(INFO) << "Loaded cached SentencePiece tokenizer from "
                       << tokenizer_cache_path_;
        return std::move(*cached);
      }
      if (!absl::IsNotFound(cached.status())) {
        ABSL_LOG(WARNING) << "Ignoring tokenizer cache "
                          << tokenizer_cache_path_ << ": " << cached.status();
      }
    }

    absl::StatusOr<std::string> spm_proto =
        tensor_api::SynthesizeSentencePieceModelFromGguf(gguf_path_);
    if (spm_proto.ok()) {
      absl::StatusOr<std::unique_ptr<Tokenizer>> spm_tok =
          litert::support::SentencePieceTokenizer::CreateFromBuffer(*spm_proto);
      if (spm_tok.ok()) {
        if (fp.has_value() && IsCacheParentWritable(tokenizer_cache_path_)) {
          WriteCachedSentencePieceProto(tokenizer_cache_path_, *fp, *spm_proto);
        }
        return std::move(*spm_tok);
      }
      ABSL_LOG(WARNING) << "Synthesized SentencePiece tokenizer failed to "
                           "load ("
                        << spm_tok.status()
                        << "); falling back to Hugging Face JSON tokenizer.";
    } else if (!absl::IsUnimplemented(spm_proto.status())) {
      ABSL_LOG(WARNING) << "SentencePiece synthesis failed for " << gguf_path_
                        << " (" << spm_proto.status()
                        << "); falling back to Hugging Face JSON tokenizer.";
    }
  }
#endif  // ENABLE_SENTENCEPIECE_TOKENIZER

  ABSL_ASSIGN_OR_RETURN(
      const std::string tok_json,
      tensor_api::SynthesizeHfTokenizerJsonFromGguf(gguf_path_));
  ABSL_ASSIGN_OR_RETURN(
      std::unique_ptr<Tokenizer> tokenizer,
      litert::support::HuggingFaceTokenizer::CreateFromJson(tok_json));
  return tokenizer;
}

LITERT_LM_REGISTER_MODEL_RESOURCES(
    ".gguf",
    [](const ModelAssets& model_assets)
        -> absl::StatusOr<std::unique_ptr<ModelResources>> {
      ABSL_ASSIGN_OR_RETURN(std::unique_ptr<TensorApiModelResources> resources,
                            TensorApiModelResources::Create(model_assets));
      return std::unique_ptr<ModelResources>(std::move(resources));
    },
    "GGUF");

}  // namespace litert::lm
