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

#include "omni/c/omni_c_api.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>  // NOLINT: path stem for model-name inference.
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "google/protobuf/message_lite.h"  // from @com_google_protobuf
#include "omni/base/io_types.h"
#include "omni/omni_engine.h"
#include "omni/omni_registry.h"
#include "omni/omni_session.h"
#include "runtime/proto/speech2text_session_config.pb.h"

namespace {

using ::litert::omni::AudioInput;
using ::litert::omni::AudioInputMetadata;
using ::litert::omni::EndOfInput;
using ::litert::omni::OmniEngine;
using ::litert::omni::OmniRegistry;
using ::litert::omni::OmniSession;
using ::litert::omni::PushInputSource;
using ::litert::omni::TextOutput;

constexpr char kVersion[] = "0.21.0-omni-c-api.1";
constexpr int kSampleRateHz = 16000;
constexpr int kNumChannels = 1;
constexpr size_t kPushChunkSamples = static_cast<size_t>(kSampleRateHz);

thread_local char g_last_error[1024] = {};

void SetErrorF(const char* fmt, ...) {
  va_list args;
  va_start(args, fmt);
  vsnprintf(g_last_error, sizeof(g_last_error), fmt, args);
  va_end(args);
}

void ClearError() { g_last_error[0] = '\0'; }

LiteRtOmniStatus MapStatus(const absl::Status& status) {
  if (absl::IsInvalidArgument(status)) return kLiteRtOmniStatusInvalidArgument;
  if (absl::IsNotFound(status)) return kLiteRtOmniStatusNotFound;
  if (absl::IsUnavailable(status)) return kLiteRtOmniStatusUnavailable;
  if (absl::IsCancelled(status)) return kLiteRtOmniStatusCancelled;
  return kLiteRtOmniStatusInternal;
}

char* AllocateCopy(absl::string_view text) {
  char* copy = static_cast<char*>(malloc(text.size() + 1));
  if (copy == nullptr) return nullptr;
  memcpy(copy, text.data(), text.size());
  copy[text.size()] = '\0';
  return copy;
}

// Mirrors the runner's `ResolveModelName`: explicit name wins, then the
// registry's path match, then the file stem.
absl::StatusOr<std::string> ResolveModelName(const LiteRtOmniAsrConfig& config) {
  if (config.model_name != nullptr && config.model_name[0] != '\0') {
    return std::string(config.model_name);
  }
  if (auto inferred = OmniRegistry::Get().FindModelNameForPath(
          absl::string_view(config.model_path));
      inferred.ok()) {
    return *std::move(inferred);
  }
  std::filesystem::path path{config.model_path};
  std::string stem = path.stem().string();
  if (stem.empty()) stem = path.parent_path().filename().string();
  if (stem.empty()) {
    return absl::InvalidArgumentError(absl::StrCat(
        "cannot infer a model name from '", config.model_path, "'"));
  }
  return stem;
}

LiteRtOmniStatus BuildSessionConfig(
    const LiteRtOmniAsrConfig& config,
    std::unique_ptr<google::protobuf::MessageLite>& out_config) {
  auto asr_config =
      std::make_unique<litert::lm::proto::Speech2TextSessionConfig>();
  asr_config->set_overlap_ratio(config.overlap_ratio > 0.0f
                                    ? config.overlap_ratio
                                    : 0.4f);
  if (config.text_merger_type == kLiteRtOmniTextMergerLevenshtein) {
    asr_config->set_text_merger_type(litert::lm::proto::Speech2TextSessionConfig::
                                         TEXT_MERGER_TYPE_LEVENSHTEIN);
  } else {
    asr_config->set_text_merger_type(litert::lm::proto::Speech2TextSessionConfig::
                                         TEXT_MERGER_TYPE_TIMESTAMP);
  }
  if (config.language != nullptr && config.language[0] != '\0') {
    asr_config->set_language(config.language);
  }
  out_config = std::move(asr_config);
  return kLiteRtOmniStatusOk;
}

}  // namespace

int32_t litert_omni_asr_run(const LiteRtOmniAsrConfig* config,
                            const float* pcm_samples, int64_t num_pcm_samples,
                            int32_t sample_rate_hz, int32_t num_channels,
                            LiteRtOmniAsrProgressFn progress, void* user_data,
                            char** out_transcript) {
  ClearError();
  if (out_transcript != nullptr) *out_transcript = nullptr;
  if (config == nullptr || out_transcript == nullptr) {
    SetErrorF("config and out_transcript must not be NULL");
    return kLiteRtOmniStatusInvalidArgument;
  }
  if (config->model_path == nullptr || config->model_path[0] == '\0') {
    SetErrorF("model_path must not be empty");
    return kLiteRtOmniStatusInvalidArgument;
  }
  if (pcm_samples == nullptr && num_pcm_samples > 0) {
    SetErrorF("pcm_samples is NULL but num_pcm_samples is %lld",
              static_cast<long long>(num_pcm_samples));
    return kLiteRtOmniStatusInvalidArgument;
  }
  if (num_pcm_samples < 0) {
    SetErrorF("num_pcm_samples must not be negative (got %lld)",
              static_cast<long long>(num_pcm_samples));
    return kLiteRtOmniStatusInvalidArgument;
  }
  if (sample_rate_hz != kSampleRateHz || num_channels != kNumChannels) {
    SetErrorF(
        "audio must be mono float32 at %d Hz (got %d Hz, %d channels) — "
        "resample on the caller side",
        kSampleRateHz, sample_rate_hz, num_channels);
    return kLiteRtOmniStatusInvalidArgument;
  }

  std::string model_name;
  if (auto resolved = ResolveModelName(*config); resolved.ok()) {
    model_name = *std::move(resolved);
  } else {
    SetErrorF("%s", resolved.status().ToString().c_str());
    return MapStatus(resolved.status());
  }
  auto registered = OmniRegistry::Get().GetRegisteredModel(model_name);
  if (!registered.ok()) {
    SetErrorF("unknown Omni model '%s': %s", model_name.c_str(),
              registered.status().ToString().c_str());
    return MapStatus(registered.status());
  }
  if (registered->metadata_proto_type_id != "litert.lm.proto.Speech2TextMetadata") {
    SetErrorF("model '%s' is not an ASR model (%s)", model_name.c_str(),
              registered->metadata_proto_type_id.c_str());
    return kLiteRtOmniStatusInvalidArgument;
  }

  std::unique_ptr<google::protobuf::MessageLite> session_config;
  if (auto status = BuildSessionConfig(*config, session_config);
      status != kLiteRtOmniStatusOk) {
    return status;
  }

  OmniEngine::Settings settings;
  settings.backend = config->backend == kLiteRtOmniBackendGpu
                         ? OmniEngine::Settings::Backend::kGpu
                         : OmniEngine::Settings::Backend::kCpu;
  settings.model_path = config->model_path;
  if (config->cache_dir != nullptr && config->cache_dir[0] != '\0') {
    settings.cache_dir = config->cache_dir;
  }
  if (config->num_threads > 0) {
    settings.num_threads = config->num_threads;
  }

  auto engine = OmniEngine::Create(model_name, settings, session_config.get());
  if (!engine.ok()) {
    SetErrorF("failed to load Omni model '%s': %s", model_name.c_str(),
              engine.status().ToString().c_str());
    return MapStatus(engine.status());
  }

  auto input_source = std::make_unique<PushInputSource>();
  PushInputSource* raw_input_source = input_source.get();
  auto session = (*engine)->CreateSession(std::move(input_source));
  if (!session.ok()) {
    SetErrorF("failed to create Omni session: %s",
              session.status().ToString().c_str());
    return MapStatus(session.status());
  }

  // PushInput always returns OkStatus for the unbounded in-memory queue
  // (omni_session.h); discard the [[nodiscard]] status explicitly — the
  // linux bazel config builds with -Werror,-Wunused-result.
  (void)raw_input_source->PushInput(
      AudioInputMetadata{.sample_rate_hz = kSampleRateHz,
                         .num_channels = kNumChannels});
  // Speech2Text pipelines coalesce ~1-second chunks; pushing in chunks keeps
  // warm-start partials flowing exactly like the reference runner.
  for (int64_t offset = 0; offset < num_pcm_samples;
       offset += static_cast<int64_t>(kPushChunkSamples)) {
    const int64_t end =
        std::min(offset + static_cast<int64_t>(kPushChunkSamples),
                 num_pcm_samples);
    (void)raw_input_source->PushInput(AudioInput{.pcm_samples = std::vector<float>(
                                pcm_samples + offset, pcm_samples + end)});
  }
  raw_input_source->Finish();

  std::string transcript;
  LiteRtOmniStatus status = kLiteRtOmniStatusOk;
  const auto append_chunk = [&](const TextOutput& text_out) {
    if (!text_out.confirmed_text.empty()) {
      if (!transcript.empty()) transcript.append(" ");
      transcript.append(text_out.confirmed_text);
    }
    if (progress != nullptr) {
      const int32_t rc = progress(transcript.c_str(),
                                  text_out.unconfirmed_text.c_str(), user_data);
      if (rc != 0) status = kLiteRtOmniStatusCancelled;
    }
  };

  while (status == kLiteRtOmniStatusOk) {
    auto next = (*session)->ProcessNext();
    if (!next.ok()) {
      if (absl::IsOutOfRange(next.status()) ||
          absl::IsNotFound(next.status())) {
        // Drain whatever is still buffered at end-of-stream.
        if (auto flushed = (*session)->Flush(); flushed.ok()) {
          if (auto* text_out = std::get_if<TextOutput>(&*flushed)) {
            append_chunk(*text_out);
          }
        }
        break;
      }
      SetErrorF("ASR pipeline failed: %s",
                next.status().ToString().c_str());
      status = MapStatus(next.status());
      break;
    }
    if (auto* text_out = std::get_if<TextOutput>(&*next)) {
      append_chunk(*text_out);
    }
  }

  if (status != kLiteRtOmniStatusOk) {
    if (status == kLiteRtOmniStatusCancelled) {
      SetErrorF("ASR run cancelled by the progress callback");
    }
    return status;
  }

  char* copy = AllocateCopy(transcript);
  if (copy == nullptr) {
    SetErrorF("out of memory copying the transcript");
    return kLiteRtOmniStatusInternal;
  }
  *out_transcript = copy;
  return kLiteRtOmniStatusOk;
}

void litert_omni_free(void* ptr) { free(ptr); }

const char* litert_omni_last_error() { return g_last_error; }

const char* litert_omni_version_string() { return kVersion; }
