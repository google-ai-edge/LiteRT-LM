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

#include "omni/c/engine.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>

#include "google/protobuf/any.pb.h"
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_format.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "litert/cc/options/litert_gpu_options.h"  // from @litert
#include "omni/c/error_reporter.h"
#include "omni/c/error_reporter_internal.h"
#include "omni/c/input_source.h"
#include "omni/c/omni_c_internal.h"
#include "omni/c/session.h"
#include "omni/omni_engine.h"
#include "omni/omni_registry.h"
#include "omni/omni_session.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "runtime/proto/any2any_session_config.pb.h"
#include "runtime/proto/omni_engine_settings.pb.h"
#include "runtime/proto/speech2text_metadata.pb.h"
#include "runtime/proto/speech2text_session_config.pb.h"
#include "runtime/proto/text2image_metadata.pb.h"
#include "runtime/proto/text2image_session_config.pb.h"
#include "runtime/proto/text2speech_metadata.pb.h"
#include "runtime/proto/text2speech_session_config.pb.h"

namespace {

using ::litert::omni::MessageLite;
using ::litert::omni::OmniEngine;
using ::litert::omni::OmniRegistry;
using ::litert::omni::OmniSession;
using ::litert::omni::PushInputSource;
using ::litert::omni::c::ParseProtoBytes;
using ::litert::omni::c::ReturnError;
using ::litert::omni::c::ToCStatus;
using ::litert::omni::c::ValidatePositiveInt32;

template <typename ProtoT>
absl::StatusOr<std::unique_ptr<MessageLite>> UnpackAnyAs(
    const ::google::protobuf::Any& any, absl::string_view field_name) {
  auto msg = std::make_unique<ProtoT>();
  if (!any.UnpackTo(msg.get())) {
    return absl::InvalidArgumentError(
        absl::StrFormat("Failed to unpack %s Any with type_url '%s'.",
                        field_name, any.type_url()));
  }
  return msg;
}

absl::StatusOr<std::unique_ptr<MessageLite>> UnpackSessionConfig(
    const ::google::protobuf::Any& any) {
  if (any.type_url().empty()) {
    return absl::InvalidArgumentError("session_config Any has empty type_url.");
  }
  if (any.Is<litert::lm::proto::Speech2TextSessionConfig>()) {
    return UnpackAnyAs<litert::lm::proto::Speech2TextSessionConfig>(
        any, "session_config");
  }
  if (any.Is<litert::lm::proto::Text2SpeechSessionConfig>()) {
    return UnpackAnyAs<litert::lm::proto::Text2SpeechSessionConfig>(
        any, "session_config");
  }
  if (any.Is<litert::lm::proto::Text2ImageSessionConfig>()) {
    return UnpackAnyAs<litert::lm::proto::Text2ImageSessionConfig>(
        any, "session_config");
  }
  if (any.Is<litert::lm::proto::Any2AnySessionConfig>()) {
    return UnpackAnyAs<litert::lm::proto::Any2AnySessionConfig>(
        any, "session_config");
  }
  return absl::InvalidArgumentError(absl::StrFormat(
      "Unsupported session_config Any type_url '%s'.", any.type_url()));
}

absl::StatusOr<std::unique_ptr<MessageLite>> UnpackMetadata(
    const ::google::protobuf::Any& any) {
  if (any.type_url().empty()) {
    return absl::InvalidArgumentError("metadata Any has empty type_url.");
  }
  if (any.Is<litert::lm::proto::Speech2TextMetadata>()) {
    return UnpackAnyAs<litert::lm::proto::Speech2TextMetadata>(any, "metadata");
  }
  if (any.Is<litert::lm::proto::Text2SpeechMetadata>()) {
    return UnpackAnyAs<litert::lm::proto::Text2SpeechMetadata>(any, "metadata");
  }
  if (any.Is<litert::lm::proto::Text2ImageMetadata>()) {
    return UnpackAnyAs<litert::lm::proto::Text2ImageMetadata>(any, "metadata");
  }
  if (any.Is<litert::lm::proto::Any2AnyMetadata>()) {
    return UnpackAnyAs<litert::lm::proto::Any2AnyMetadata>(any, "metadata");
  }
  return absl::InvalidArgumentError(absl::StrFormat(
      "Unsupported metadata Any type_url '%s'.", any.type_url()));
}

}  // namespace

extern "C" {

LiteRtOmniStatusCode litert_omni_engine_create(
    const char* model_name, const uint8_t* settings_proto,
    size_t settings_proto_size, const uint8_t* session_config_proto,
    size_t session_config_proto_size, const uint8_t* metadata_proto,
    size_t metadata_proto_size, LiteRtOmniEngine** out_engine) {
  LITERT_OMNI_C_RETURN_IF_NULL(out_engine);
  *out_engine = nullptr;

  LITERT_OMNI_C_ASSIGN_OR_RETURN(
      litert::lm::proto::OmniEngineSettings proto,
      ParseProtoBytes<litert::lm::proto::OmniEngineSettings>(
          settings_proto, settings_proto_size, "settings_proto"));

  OmniEngine::Settings cpp_settings;
  if (proto.has_backend()) {
    switch (static_cast<int>(proto.backend())) {
      case litert::lm::proto::OmniEngineSettings::BACKEND_UNSPECIFIED:
      case litert::lm::proto::OmniEngineSettings::BACKEND_CPU:
        cpp_settings.backend = OmniEngine::Settings::Backend::kCpu;
        break;
      case litert::lm::proto::OmniEngineSettings::BACKEND_GPU:
        cpp_settings.backend = OmniEngine::Settings::Backend::kGpu;
        break;
      case litert::lm::proto::OmniEngineSettings::BACKEND_NPU:
        cpp_settings.backend = OmniEngine::Settings::Backend::kNpu;
        break;
      default:
        return ReturnError(
            absl::StatusCode::kInvalidArgument,
            absl::StrFormat("Unknown OmniEngineSettings.Backend value: %d.",
                            static_cast<int>(proto.backend())));
    }
  }
  if (proto.has_cache_dir()) {
    cpp_settings.cache_dir = proto.cache_dir();
  }
  if (proto.has_num_threads()) {
    if (LiteRtOmniStatusCode s =
            ValidatePositiveInt32(proto.num_threads(), "num_threads");
        s != kLiteRtOmniStatusOk) {
      return s;
    }
    cpp_settings.num_threads = static_cast<int>(proto.num_threads());
  }
  if (proto.has_gpu_precision()) {
    switch (static_cast<int>(proto.gpu_precision())) {
      case litert::lm::proto::OmniEngineSettings::GPU_PRECISION_UNSPECIFIED:
        cpp_settings.gpu_precision = std::nullopt;
        break;
      case litert::lm::proto::OmniEngineSettings::GPU_PRECISION_FP16:
        cpp_settings.gpu_precision = ::litert::GpuOptions::Precision::kFp16;
        break;
      case litert::lm::proto::OmniEngineSettings::
          GPU_PRECISION_FP16_WITH_FP32_ACCUM:
        cpp_settings.gpu_precision =
            ::litert::GpuOptions::Precision::kFp16WithFp32Accum;
        break;
      case litert::lm::proto::OmniEngineSettings::GPU_PRECISION_FP32:
        cpp_settings.gpu_precision = ::litert::GpuOptions::Precision::kFp32;
        break;
      default:
        return ReturnError(
            absl::StatusCode::kInvalidArgument,
            absl::StrFormat(
                "Unknown OmniEngineSettings.GpuPrecision value: %d.",
                static_cast<int>(proto.gpu_precision())));
    }
  }
  if (proto.has_model_path()) {
    cpp_settings.model_path = proto.model_path();
  }
  if (proto.has_model_remote_url()) {
    cpp_settings.model_remote_url = proto.model_remote_url();
  }
  if (proto.has_npu_model_remote_url_pattern()) {
    cpp_settings.npu_model_remote_url_pattern =
        proto.npu_model_remote_url_pattern();
  }
  if (proto.has_tokenizer_path()) {
    cpp_settings.tokenizer_path = proto.tokenizer_path();
  }
  if (proto.has_tokenizer_remote_url()) {
    cpp_settings.tokenizer_remote_url = proto.tokenizer_remote_url();
  }
  if (proto.has_litert_dispatch_lib_dir()) {
    cpp_settings.litert_dispatch_lib_dir = proto.litert_dispatch_lib_dir();
  }
  if (proto.has_npu_allow_cpu_fallback()) {
    cpp_settings.npu_allow_cpu_fallback = proto.npu_allow_cpu_fallback();
  }

  std::unique_ptr<MessageLite> session_config;
  LITERT_OMNI_C_ASSIGN_OR_RETURN(
      ::google::protobuf::Any session_config_any,
      ParseProtoBytes<::google::protobuf::Any>(session_config_proto,
                                               session_config_proto_size,
                                               "session_config_proto"));
  if (session_config_proto_size > 0) {
    LITERT_OMNI_C_ASSIGN_OR_RETURN(session_config,
                                   UnpackSessionConfig(session_config_any));
  }

  std::unique_ptr<MessageLite> metadata;
  LITERT_OMNI_C_ASSIGN_OR_RETURN(
      ::google::protobuf::Any metadata_any,
      ParseProtoBytes<::google::protobuf::Any>(
          metadata_proto, metadata_proto_size, "metadata_proto"));
  if (metadata_proto_size > 0) {
    LITERT_OMNI_C_ASSIGN_OR_RETURN(metadata, UnpackMetadata(metadata_any));
  }

  std::string resolved_model_name =
      model_name != nullptr ? std::string(model_name) : "";
  if (resolved_model_name.empty()) {
    if (cpp_settings.model_path.empty()) {
      return ReturnError(
          absl::StatusCode::kInvalidArgument,
          "Either model_name or settings.model_path must be set.");
    }
    LITERT_OMNI_C_ASSIGN_OR_RETURN(
        resolved_model_name,
        OmniRegistry::Get().FindModelNameForPath(cpp_settings.model_path));
  }

  LITERT_OMNI_C_ASSIGN_OR_RETURN(
      std::unique_ptr<OmniEngine> engine,
      OmniEngine::Create(resolved_model_name, cpp_settings,
                         session_config.get(), metadata.get()));
  std::string cached_name(engine->model_name());
  *out_engine = new LiteRtOmniEngine{
      std::shared_ptr<OmniEngine>(std::move(engine)), std::move(cached_name)};
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode litert_omni_engine_get_model_name(
    const LiteRtOmniEngine* engine, const char** out_model_name) {
  LITERT_OMNI_C_RETURN_IF_NULL(out_model_name);
  *out_model_name = nullptr;
  LITERT_OMNI_C_RETURN_IF_NULL(engine);
  *out_model_name = engine->model_name.c_str();
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode litert_omni_engine_create_session(
    LiteRtOmniEngine* engine, LiteRtOmniInputSource* input_source,
    LiteRtOmniSession** out_session) {
  LITERT_OMNI_C_RETURN_IF_NULL(out_session);
  *out_session = nullptr;
  LITERT_OMNI_C_RETURN_IF_NULL(engine);
  LITERT_OMNI_C_RETURN_IF_NULL(input_source);

  if (input_source->owned_source == nullptr) {
    return ReturnError(absl::StatusCode::kFailedPrecondition,
                       "InputSource is already bound to a session.");
  }
  std::unique_ptr<PushInputSource> stage =
      std::move(input_source->owned_source);

  absl::StatusOr<std::unique_ptr<OmniSession>> session_or =
      engine->engine->CreateSession(std::move(stage));
  if (!session_or.ok()) {
    input_source->source = nullptr;
    return ToCStatus(session_or.status());
  }
  std::shared_ptr<OmniSession> shared_session(std::move(*session_or));
  input_source->bound_session = shared_session;
  *out_session =
      new LiteRtOmniSession{engine->engine, std::move(shared_session)};
  return kLiteRtOmniStatusOk;
}

void litert_omni_engine_delete(LiteRtOmniEngine* engine) { delete engine; }

}  // extern "C"
