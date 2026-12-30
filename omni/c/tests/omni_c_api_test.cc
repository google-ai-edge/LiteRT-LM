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

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <thread>  // NOLINT: Required for thread-local error isolation tests.
#include <utility>
#include <vector>

#include "google/protobuf/any.pb.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/synchronization/notification.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "omni/c/api.h"
#include "omni/c/error_reporter_internal.h"
#include "omni/c/tests/c_abi_enum_test_helper.h"
#include "runtime/proto/any2any_metadata.pb.h"
#include "runtime/proto/any2any_model_type.pb.h"
#include "runtime/proto/any2any_session_config.pb.h"
#include "runtime/proto/image_gen_model_type.pb.h"
#include "runtime/proto/omni_engine_settings.pb.h"
#include "runtime/proto/omni_io.pb.h"
#include "runtime/proto/speech2text_metadata.pb.h"
#include "runtime/proto/speech2text_model_type.pb.h"
#include "runtime/proto/speech2text_session_config.pb.h"
#include "runtime/proto/text2image_metadata.pb.h"
#include "runtime/proto/text2image_session_config.pb.h"
#include "runtime/proto/text2speech_metadata.pb.h"
#include "runtime/proto/text2speech_model_type.pb.h"
#include "runtime/proto/text2speech_session_config.pb.h"
#include "runtime/util/logging.h"

namespace {

using ::litert::lm::proto::Any2AnyMetadata;
using ::litert::lm::proto::Any2AnySessionConfig;
using ::litert::lm::proto::OmniAudioInputMetadata;
using ::litert::lm::proto::OmniAudioOutputMetadata;
using ::litert::lm::proto::OmniEngineSettings;
using ::litert::lm::proto::OmniImageGenInputMetadata;
using ::litert::lm::proto::OmniImageInputMetadata;
using ::litert::lm::proto::OmniImageOutputMetadata;
using ::litert::lm::proto::Speech2TextMetadata;
using ::litert::lm::proto::Speech2TextSessionConfig;
using ::litert::lm::proto::Text2ImageMetadata;
using ::litert::lm::proto::Text2ImageSessionConfig;
using ::litert::lm::proto::Text2SpeechMetadata;
using ::litert::lm::proto::Text2SpeechSessionConfig;
using ::testing::AnyOf;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

using StringListPtr =
    std::unique_ptr<LiteRtOmniStringList,
                    decltype(&litert_omni_string_list_delete)>;
using EnginePtr =
    std::unique_ptr<LiteRtOmniEngine, decltype(&litert_omni_engine_delete)>;
using InputSourcePtr =
    std::unique_ptr<LiteRtOmniInputSource,
                    decltype(&litert_omni_input_source_delete)>;
using SessionPtr =
    std::unique_ptr<LiteRtOmniSession, decltype(&litert_omni_session_delete)>;
using OutputPtr =
    std::unique_ptr<LiteRtOmniOutput, decltype(&litert_omni_output_delete)>;

template <typename ProtoT>
std::string SerializeProto(const ProtoT& proto) {
  std::string out;
  EXPECT_TRUE(proto.SerializeToString(&out));
  return out;
}

template <typename ProtoT>
std::string PackAndSerializeAny(const ProtoT& proto) {
  ::google::protobuf::Any any;
  EXPECT_TRUE(any.PackFrom(proto));
  return SerializeProto(any);
}

const uint8_t* AsBytes(const std::string& bytes) {
  return bytes.empty() ? nullptr
                       : reinterpret_cast<const uint8_t*>(bytes.data());
}

LiteRtOmniStatusCode CreateEngine(const char* model_name,
                                  const OmniEngineSettings* settings,
                                  const std::string& session_config_bytes,
                                  const std::string& metadata_bytes,
                                  LiteRtOmniEngine** out_engine) {
  std::string settings_bytes =
      settings != nullptr ? SerializeProto(*settings) : "";
  return litert_omni_engine_create(
      model_name, AsBytes(settings_bytes), settings_bytes.size(),
      AsBytes(session_config_bytes), session_config_bytes.size(),
      AsBytes(metadata_bytes), metadata_bytes.size(), out_engine);
}

EnginePtr MakeEngine(const char* model_name,
                     const OmniEngineSettings* settings = nullptr,
                     const std::string& session_config_bytes = "",
                     const std::string& metadata_bytes = "") {
  LiteRtOmniEngine* raw = nullptr;
  EXPECT_EQ(CreateEngine(model_name, settings, session_config_bytes,
                         metadata_bytes, &raw),
            kLiteRtOmniStatusOk);
  return EnginePtr(raw, &litert_omni_engine_delete);
}

InputSourcePtr MakeInputSource() {
  LiteRtOmniInputSource* raw = nullptr;
  EXPECT_EQ(litert_omni_input_source_create(&raw), kLiteRtOmniStatusOk);
  return InputSourcePtr(raw, &litert_omni_input_source_delete);
}

SessionPtr MakeSession(LiteRtOmniEngine* engine,
                       LiteRtOmniInputSource* source) {
  LiteRtOmniSession* raw = nullptr;
  EXPECT_EQ(litert_omni_engine_create_session(engine, source, &raw),
            kLiteRtOmniStatusOk);
  return SessionPtr(raw, &litert_omni_session_delete);
}

LiteRtOmniStatusCode PushAudioMetadata(LiteRtOmniInputSource* source,
                                       const OmniAudioInputMetadata& meta) {
  std::string serialized = SerializeProto(meta);
  return litert_omni_input_source_push_audio_metadata(
      source, AsBytes(serialized), serialized.size());
}

LiteRtOmniStatusCode PushImageWithMeta(LiteRtOmniInputSource* source,
                                       const uint8_t* bytes, size_t num_bytes,
                                       const OmniImageInputMetadata& meta) {
  std::string serialized = SerializeProto(meta);
  return litert_omni_input_source_push_image(
      source, bytes, num_bytes, AsBytes(serialized), serialized.size());
}

LiteRtOmniStatusCode PushImageGenMetadata(
    LiteRtOmniInputSource* source, const OmniImageGenInputMetadata& meta) {
  std::string serialized = SerializeProto(meta);
  return litert_omni_input_source_push_image_gen_metadata(
      source, AsBytes(serialized), serialized.size());
}

OmniAudioOutputMetadata ParseAudioOutputMetadata(const uint8_t* bytes,
                                                 size_t size) {
  EXPECT_NE(bytes, nullptr);
  EXPECT_GT(size, 0u);
  OmniAudioOutputMetadata meta;
  EXPECT_TRUE(meta.ParseFromArray(bytes, static_cast<int>(size)));
  return meta;
}

OmniImageOutputMetadata ParseImageOutputMetadata(const uint8_t* bytes,
                                                 size_t size) {
  EXPECT_NE(bytes, nullptr);
  EXPECT_GT(size, 0u);
  OmniImageOutputMetadata meta;
  EXPECT_TRUE(meta.ParseFromArray(bytes, static_cast<int>(size)));
  return meta;
}

// =============================================================================
// Error Reporter Tests
// =============================================================================

LiteRtOmniStatusCode ReturnIfNullEntryPoint(const int* arg) {
  LITERT_OMNI_C_RETURN_IF_NULL(arg);
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode ReturnIfErrorEntryPoint(const absl::Status& status,
                                             bool* reached_end) {
  LITERT_OMNI_C_RETURN_IF_ERROR(status);
  *reached_end = true;
  return kLiteRtOmniStatusOk;
}

LiteRtOmniStatusCode AssignOrReturnEntryPoint(absl::StatusOr<std::string> input,
                                              std::string* out) {
  LITERT_OMNI_C_ASSIGN_OR_RETURN(std::string value, std::move(input));
  LITERT_OMNI_C_ASSIGN_OR_RETURN(*out,
                                 absl::StatusOr<std::string>(value + "!"));
  return kLiteRtOmniStatusOk;
}

TEST(OmniErrorReporterTest, PosixSemanticsAndThreadIsolation) {
  litert_omni_clear_last_error();
  EXPECT_EQ(litert_omni_get_last_error_message(), nullptr);

  EXPECT_EQ(litert_omni_get_api_version(nullptr, nullptr, nullptr),
            kLiteRtOmniStatusInvalidArgument);
  ASSERT_NE(litert_omni_get_last_error_message(), nullptr);
  EXPECT_THAT(litert_omni_get_last_error_message(),
              HasSubstr("out_major must not be NULL"));

  // A subsequent succeeding API call MUST NOT clear the error (POSIX errno).
  int major = 0;
  int minor = 0;
  int patch = 0;
  EXPECT_EQ(litert_omni_get_api_version(&major, &minor, &patch),
            kLiteRtOmniStatusOk);
  ASSERT_NE(litert_omni_get_last_error_message(), nullptr);
  EXPECT_THAT(litert_omni_get_last_error_message(),
              HasSubstr("out_major must not be NULL"));

  // Worker thread has an isolated error slot.
  std::thread worker([]() {
    EXPECT_EQ(litert_omni_get_last_error_message(), nullptr);
    litert::omni::c::SetLastError(absl::NotFoundError("worker error"));
    ASSERT_NE(litert_omni_get_last_error_message(), nullptr);
    EXPECT_THAT(litert_omni_get_last_error_message(),
                HasSubstr("worker error"));
  });
  worker.join();

  EXPECT_THAT(litert_omni_get_last_error_message(),
              HasSubstr("out_major must not be NULL"));

  litert_omni_clear_last_error();
  EXPECT_EQ(litert_omni_get_last_error_message(), nullptr);
}

TEST(OmniErrorReporterTest, InternalHelpersAndMacros) {
  litert_omni_clear_last_error();
  EXPECT_EQ(litert::omni::c::ToLiteRtOmniStatusCode(absl::StatusCode::kOk),
            kLiteRtOmniStatusOk);
  EXPECT_EQ(
      litert::omni::c::ToLiteRtOmniStatusCode(absl::StatusCode::kDataLoss),
      kLiteRtOmniStatusDataLoss);
  EXPECT_EQ(litert::omni::c::ToLiteRtOmniStatusCode(
                static_cast<absl::StatusCode>(999)),
            kLiteRtOmniStatusUnknown);

  litert::omni::c::SetLastError(absl::InternalError("set internal"));
  EXPECT_THAT(litert_omni_get_last_error_message(), HasSubstr("set internal"));
  litert::omni::c::SetLastError(absl::OkStatus());
  EXPECT_EQ(litert_omni_get_last_error_message(), nullptr);

  EXPECT_EQ(litert::omni::c::ToCStatus(absl::NotFoundError("missing")),
            kLiteRtOmniStatusNotFound);
  EXPECT_THAT(litert_omni_get_last_error_message(), HasSubstr("missing"));
  EXPECT_EQ(litert::omni::c::ToCStatus(absl::OkStatus()), kLiteRtOmniStatusOk);
  EXPECT_THAT(litert_omni_get_last_error_message(), HasSubstr("missing"));

  EXPECT_EQ(ReturnIfNullEntryPoint(nullptr), kLiteRtOmniStatusInvalidArgument);
  int val = 1;
  EXPECT_EQ(ReturnIfNullEntryPoint(&val), kLiteRtOmniStatusOk);

  bool reached = false;
  EXPECT_EQ(ReturnIfErrorEntryPoint(absl::UnavailableError("busy"), &reached),
            kLiteRtOmniStatusUnavailable);
  EXPECT_FALSE(reached);
  EXPECT_EQ(ReturnIfErrorEntryPoint(absl::OkStatus(), &reached),
            kLiteRtOmniStatusOk);
  EXPECT_TRUE(reached);

  std::string out;
  EXPECT_EQ(AssignOrReturnEntryPoint(std::string("hi"), &out),
            kLiteRtOmniStatusOk);
  EXPECT_EQ(out, "hi!");
  out.clear();
  EXPECT_EQ(AssignOrReturnEntryPoint(absl::AbortedError("stop"), &out),
            kLiteRtOmniStatusAborted);
  EXPECT_TRUE(out.empty());

  // RawEnumValue reads arbitrary bit patterns without UB.
  for (const int raw : {-1, 4, 99, 1024}) {
    alignas(LiteRtOmniLogSeverity) char storage[sizeof(LiteRtOmniLogSeverity)];
    std::memcpy(storage, &raw, sizeof(raw));
    const auto* ptr = reinterpret_cast<const LiteRtOmniLogSeverity*>(storage);
    EXPECT_EQ(litert::omni::c::RawEnumValue(*ptr), raw);
  }
}

// =============================================================================
// Version & Logging Tests
// =============================================================================

TEST(OmniCApiTest, ApiVersionSuccessAndNullOutParamsUntouched) {
  int major = 99;
  int minor = 99;
  int patch = 99;

  EXPECT_EQ(litert_omni_get_api_version(nullptr, &minor, &patch),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(minor, 99);
  EXPECT_EQ(patch, 99);

  EXPECT_EQ(litert_omni_get_api_version(&major, nullptr, &patch),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(major, 99);
  EXPECT_EQ(patch, 99);

  EXPECT_EQ(litert_omni_get_api_version(&major, &minor, nullptr),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(major, 99);
  EXPECT_EQ(minor, 99);

  EXPECT_EQ(litert_omni_get_api_version(&major, &minor, &patch),
            kLiteRtOmniStatusOk);
  EXPECT_EQ(major, LITERT_OMNI_C_API_VERSION_MAJOR);
  EXPECT_EQ(minor, LITERT_OMNI_C_API_VERSION_MINOR);
  EXPECT_EQ(patch, LITERT_OMNI_C_API_VERSION_PATCH);
}

TEST(OmniCApiTest, SetMinLogLevelValidAndInvalidAcrossCAbi) {
  const auto saved = litert::lm::GetMinLogSeverity();
  for (const LiteRtOmniLogSeverity sev :
       {kLiteRtOmniLogSeverityVerbose, kLiteRtOmniLogSeverityDebug,
        kLiteRtOmniLogSeverityInfo, kLiteRtOmniLogSeverityWarning,
        kLiteRtOmniLogSeverityError, kLiteRtOmniLogSeverityFatal,
        kLiteRtOmniLogSeveritySilent}) {
    EXPECT_EQ(litert_omni_set_min_log_level(sev), kLiteRtOmniStatusOk);
  }
  EXPECT_EQ(c_abi_omni_test_set_min_log_level(-1),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(c_abi_omni_test_set_min_log_level(42),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_THAT(litert_omni_get_last_error_message(),
              HasSubstr("Unknown LiteRtOmniLogSeverity"));
  if (saved.has_value()) {
    litert::lm::SetMinLogSeverity(*saved);
  }
}

// =============================================================================
// Registry Introspection Tests
// =============================================================================

TEST(OmniCApiTest, RegistryIntrospectionAndStringListBounds) {
  bool registered = true;
  EXPECT_EQ(litert_omni_is_model_registered(nullptr, &registered),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_TRUE(registered);
  EXPECT_EQ(litert_omni_is_model_registered("fake-asr", nullptr),
            kLiteRtOmniStatusInvalidArgument);

  EXPECT_EQ(litert_omni_is_model_registered("fake-asr", &registered),
            kLiteRtOmniStatusOk);
  EXPECT_TRUE(registered);
  EXPECT_EQ(
      litert_omni_is_model_registered("nonexistent-model-xyz", &registered),
      kLiteRtOmniStatusOk);
  EXPECT_FALSE(registered);

  EXPECT_EQ(litert_omni_list_registered_models(nullptr),
            kLiteRtOmniStatusInvalidArgument);

  LiteRtOmniStringList* raw_list = nullptr;
  ASSERT_EQ(litert_omni_list_registered_models(&raw_list), kLiteRtOmniStatusOk);
  ASSERT_NE(raw_list, nullptr);
  StringListPtr list(raw_list, &litert_omni_string_list_delete);

  size_t count = 0;
  EXPECT_EQ(litert_omni_string_list_get_count(nullptr, &count),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_string_list_get_count(list.get(), nullptr),
            kLiteRtOmniStatusInvalidArgument);
  ASSERT_EQ(litert_omni_string_list_get_count(list.get(), &count),
            kLiteRtOmniStatusOk);
  EXPECT_GE(count, 5u);

  std::vector<std::string> names;
  for (size_t i = 0; i < count; ++i) {
    const char* name = nullptr;
    ASSERT_EQ(litert_omni_string_list_get_at(list.get(), i, &name),
              kLiteRtOmniStatusOk);
    ASSERT_NE(name, nullptr);
    names.emplace_back(name);
  }
  EXPECT_THAT(names, Contains("fake-asr"));
  EXPECT_THAT(names, Contains("fake-tts"));
  EXPECT_THAT(names, Contains("fake-t2i"));
  EXPECT_THAT(names, Contains("fake-any2any"));
  EXPECT_THAT(names, Contains("fake-error"));

  for (size_t i = 1; i < names.size(); ++i) {
    EXPECT_LE(names[i - 1], names[i]);
  }

  const char* out_of_range = "sentinel";
  EXPECT_EQ(litert_omni_string_list_get_at(list.get(), count, &out_of_range),
            kLiteRtOmniStatusOutOfRange);
  EXPECT_EQ(out_of_range, nullptr);
  EXPECT_EQ(litert_omni_string_list_get_at(nullptr, 0, &out_of_range),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_string_list_get_at(list.get(), 0, nullptr),
            kLiteRtOmniStatusInvalidArgument);

  litert_omni_string_list_delete(nullptr);
}

// =============================================================================
// Engine Creation, Settings Proto Validation & All-Field Propagation
// =============================================================================

TEST(OmniCApiTest, EngineCreateProtoValidationAndErrors) {
  const uint8_t dummy = 0;
  const uint8_t corrupt[] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                             0xFF, 0xFF, 0xFF, 0xFF, 0x01};
  // Encoded `google.protobuf.Any` with explicitly empty `type_url` (field 1,
  // length 0: `0x0a 0x00`).
  const uint8_t empty_type_url_any[] = {0x0A, 0x00};
  const size_t over_int_max =
      static_cast<size_t>(std::numeric_limits<int>::max()) + 1;

  // NULL out_engine.
  EXPECT_EQ(litert_omni_engine_create("fake-asr", nullptr, 0, nullptr, 0,
                                      nullptr, 0, nullptr),
            kLiteRtOmniStatusInvalidArgument);

  // Neither model_name nor settings.model_path set -> InvalidArgument.
  LiteRtOmniEngine* engine = reinterpret_cast<LiteRtOmniEngine*>(0x1);
  EXPECT_EQ(litert_omni_engine_create(nullptr, nullptr, 0, nullptr, 0, nullptr,
                                      0, &engine),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(engine, nullptr);
  EXPECT_EQ(litert_omni_engine_create("", nullptr, 0, nullptr, 0, nullptr, 0,
                                      &engine),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(engine, nullptr);

  // Non-null pointers with size == 0 succeed as defaults/no-override.
  ASSERT_EQ(litert_omni_engine_create("fake-asr", &dummy, 0, &dummy, 0, &dummy,
                                      0, &engine),
            kLiteRtOmniStatusOk);
  ASSERT_NE(engine, nullptr);
  litert_omni_engine_delete(engine);
  engine = nullptr;

  // settings_proto validation: NULL+size>0, >INT_MAX, corrupt bytes.
  EXPECT_EQ(litert_omni_engine_create("fake-asr", nullptr, 4, nullptr, 0,
                                      nullptr, 0, &engine),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_engine_create("fake-asr", &dummy, over_int_max, nullptr,
                                      0, nullptr, 0, &engine),
            kLiteRtOmniStatusOutOfRange);
  EXPECT_EQ(litert_omni_engine_create("fake-asr", corrupt, sizeof(corrupt),
                                      nullptr, 0, nullptr, 0, &engine),
            kLiteRtOmniStatusInvalidArgument);

  // Unknown open proto3 enum values on wire (no C++ enum UB):
  // Field 1 (backend, wire type 0 -> tag 0x08) = 99 (0x63).
  const uint8_t bad_backend[] = {0x08, 0x63};
  EXPECT_EQ(
      litert_omni_engine_create("fake-asr", bad_backend, sizeof(bad_backend),
                                nullptr, 0, nullptr, 0, &engine),
      kLiteRtOmniStatusInvalidArgument);
  EXPECT_THAT(litert_omni_get_last_error_message(),
              HasSubstr("Unknown OmniEngineSettings.Backend"));
  EXPECT_EQ(engine, nullptr);

  // Field 4 (gpu_precision, wire type 0 -> tag 0x20) = 99 (0x63).
  const uint8_t bad_gpu_prec[] = {0x20, 0x63};
  EXPECT_EQ(
      litert_omni_engine_create("fake-asr", bad_gpu_prec, sizeof(bad_gpu_prec),
                                nullptr, 0, nullptr, 0, &engine),
      kLiteRtOmniStatusInvalidArgument);
  EXPECT_THAT(litert_omni_get_last_error_message(),
              HasSubstr("Unknown OmniEngineSettings.GpuPrecision"));
  EXPECT_EQ(engine, nullptr);

  // Non-positive num_threads -> InvalidArgument.
  for (const int32_t bad_threads : {0, -4}) {
    OmniEngineSettings settings;
    settings.set_num_threads(bad_threads);
    EXPECT_EQ(CreateEngine("fake-tts", &settings, "", "", &engine),
              kLiteRtOmniStatusInvalidArgument);
    EXPECT_EQ(engine, nullptr);
  }

  // session_config_proto validation: NULL+size>0, >INT_MAX, corrupt, empty
  // type_url, unsupported type_url, corrupt Any payload.
  EXPECT_EQ(litert_omni_engine_create("fake-asr", nullptr, 0, nullptr, 4,
                                      nullptr, 0, &engine),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_engine_create("fake-asr", nullptr, 0, &dummy,
                                      over_int_max, nullptr, 0, &engine),
            kLiteRtOmniStatusOutOfRange);
  EXPECT_EQ(litert_omni_engine_create("fake-asr", nullptr, 0, corrupt,
                                      sizeof(corrupt), nullptr, 0, &engine),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_engine_create(
                "fake-asr", nullptr, 0, empty_type_url_any,
                sizeof(empty_type_url_any), nullptr, 0, &engine),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_THAT(litert_omni_get_last_error_message(),
              HasSubstr("empty type_url"));
  {
    ::google::protobuf::Any any;
    any.set_type_url("type.googleapis.com/unknown.Config");
    EXPECT_EQ(
        CreateEngine("fake-asr", nullptr, SerializeProto(any), "", &engine),
        kLiteRtOmniStatusInvalidArgument);
    EXPECT_THAT(litert_omni_get_last_error_message(),
                HasSubstr("Unsupported session_config Any"));
  }
  {
    ::google::protobuf::Any any;
    any.set_type_url(
        "type.googleapis.com/litert.lm.proto.Speech2TextSessionConfig");
    any.set_value(
        std::string(reinterpret_cast<const char*>(corrupt), sizeof(corrupt)));
    EXPECT_EQ(
        CreateEngine("fake-asr", nullptr, SerializeProto(any), "", &engine),
        kLiteRtOmniStatusInvalidArgument);
    EXPECT_THAT(litert_omni_get_last_error_message(),
                HasSubstr("Failed to unpack session_config Any"));
  }

  // metadata_proto validation: NULL+size>0, >INT_MAX, corrupt, empty type_url,
  // unsupported type_url, corrupt Any payload.
  EXPECT_EQ(litert_omni_engine_create("fake-asr", nullptr, 0, nullptr, 0,
                                      nullptr, 4, &engine),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_engine_create("fake-asr", nullptr, 0, nullptr, 0,
                                      &dummy, over_int_max, &engine),
            kLiteRtOmniStatusOutOfRange);
  EXPECT_EQ(litert_omni_engine_create("fake-asr", nullptr, 0, nullptr, 0,
                                      corrupt, sizeof(corrupt), &engine),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_engine_create("fake-asr", nullptr, 0, nullptr, 0,
                                      empty_type_url_any,
                                      sizeof(empty_type_url_any), &engine),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_THAT(litert_omni_get_last_error_message(),
              HasSubstr("empty type_url"));
  {
    ::google::protobuf::Any any;
    any.set_type_url("type.googleapis.com/unknown.Metadata");
    EXPECT_EQ(
        CreateEngine("fake-asr", nullptr, "", SerializeProto(any), &engine),
        kLiteRtOmniStatusInvalidArgument);
    EXPECT_THAT(litert_omni_get_last_error_message(),
                HasSubstr("Unsupported metadata Any"));
  }
  {
    ::google::protobuf::Any any;
    any.set_type_url("type.googleapis.com/litert.lm.proto.Speech2TextMetadata");
    any.set_value(
        std::string(reinterpret_cast<const char*>(corrupt), sizeof(corrupt)));
    EXPECT_EQ(
        CreateEngine("fake-asr", nullptr, "", SerializeProto(any), &engine),
        kLiteRtOmniStatusInvalidArgument);
    EXPECT_THAT(litert_omni_get_last_error_message(),
                HasSubstr("Failed to unpack metadata Any"));
  }

  // Unrecognized settings.model_path -> NotFound.
  {
    OmniEngineSettings settings;
    settings.set_model_path("/nonexistent/unknown_xyz.litertlm");
    EXPECT_EQ(CreateEngine(nullptr, &settings, "", "", &engine),
              kLiteRtOmniStatusNotFound);
    EXPECT_EQ(engine, nullptr);
  }

  // Model name inferred from settings.model_path when model_name is NULL or "".
  for (const char* name_arg : {static_cast<const char*>(nullptr), ""}) {
    OmniEngineSettings settings;
    settings.set_model_path("/models/fake-tts.litertlm");
    ASSERT_EQ(CreateEngine(name_arg, &settings, "", "", &engine),
              kLiteRtOmniStatusOk);
    ASSERT_NE(engine, nullptr);
    EnginePtr owned(engine, &litert_omni_engine_delete);

    const char* model_name = "sentinel";
    EXPECT_EQ(litert_omni_engine_get_model_name(nullptr, &model_name),
              kLiteRtOmniStatusInvalidArgument);
    EXPECT_EQ(model_name, nullptr);
    EXPECT_EQ(litert_omni_engine_get_model_name(owned.get(), nullptr),
              kLiteRtOmniStatusInvalidArgument);
    ASSERT_EQ(litert_omni_engine_get_model_name(owned.get(), &model_name),
              kLiteRtOmniStatusOk);
    EXPECT_STREQ(model_name, "fake-tts");
  }

  // Mismatched session_config type -> InvalidArgument.
  {
    Speech2TextSessionConfig wrong_cfg;
    EXPECT_EQ(CreateEngine("fake-tts", nullptr, PackAndSerializeAny(wrong_cfg),
                           "", &engine),
              kLiteRtOmniStatusInvalidArgument);
    EXPECT_EQ(engine, nullptr);
  }

  // Mismatched metadata type -> InvalidArgument.
  {
    Speech2TextMetadata wrong_meta;
    EXPECT_EQ(CreateEngine("fake-tts", nullptr, "",
                           PackAndSerializeAny(wrong_meta), &engine),
              kLiteRtOmniStatusInvalidArgument);
    EXPECT_EQ(engine, nullptr);
  }

  // Injected engine create failure propagates underlying status code.
  {
    OmniEngineSettings settings;
    settings.set_model_path("fail_engine_create");
    EXPECT_EQ(CreateEngine("fake-error", &settings, "", "", &engine),
              kLiteRtOmniStatusPermissionDenied);
    EXPECT_EQ(engine, nullptr);
    EXPECT_THAT(litert_omni_get_last_error_message(),
                HasSubstr("Injected engine create failure"));
  }

  litert_omni_engine_delete(nullptr);
}

TEST(OmniCApiTest, EngineSettingsAllFieldsAndEnumValuesPropagation) {
  auto query_settings = [](const OmniEngineSettings& settings) -> std::string {
    EnginePtr engine = MakeEngine("fake-tts", &settings);
    InputSourcePtr source = MakeInputSource();
    SessionPtr session = MakeSession(engine.get(), source.get());
    EXPECT_EQ(
        litert_omni_input_source_push_text(source.get(), "__settings__", 12),
        kLiteRtOmniStatusOk);
    LiteRtOmniOutput* raw_out = nullptr;
    EXPECT_EQ(litert_omni_session_process_next(session.get(), &raw_out),
              kLiteRtOmniStatusOk);
    OutputPtr out(raw_out, &litert_omni_output_delete);
    const char* text = nullptr;
    const char* unconfirmed = nullptr;
    EXPECT_EQ(litert_omni_output_get_text(out.get(), &text, &unconfirmed),
              kLiteRtOmniStatusOk);
    return text != nullptr ? std::string(text) : "";
  };

  // Set all 11 fields on OmniEngineSettings.
  OmniEngineSettings full;
  full.set_backend(OmniEngineSettings::BACKEND_GPU);
  full.set_cache_dir(":nocache");
  full.set_num_threads(3);
  full.set_gpu_precision(
      OmniEngineSettings::GPU_PRECISION_FP16_WITH_FP32_ACCUM);
  full.set_model_path("/tmp/fake-tts.litertlm");
  full.set_model_remote_url("https://example.com/model");
  full.set_npu_model_remote_url_pattern("https://example.com/npu/%s");
  full.set_tokenizer_path("/tmp/tok.json");
  full.set_tokenizer_remote_url("https://example.com/tok");
  full.set_litert_dispatch_lib_dir("/tmp/dispatch");
  full.set_npu_allow_cpu_fallback(true);

  EXPECT_EQ(query_settings(full),
            "backend=1|cache=:nocache|threads=3|gpu_prec=3|"
            "path=/tmp/fake-tts.litertlm|url=https://example.com/model|"
            "npu_url=https://example.com/npu/%s|tok=/tmp/tok.json|"
            "tok_url=https://example.com/tok|dispatch=/tmp/dispatch|"
            "npu_fallback=1");

  // Exercise remaining valid Backend and GpuPrecision enum values.
  {
    OmniEngineSettings s;
    s.set_backend(OmniEngineSettings::BACKEND_UNSPECIFIED);
    s.set_gpu_precision(OmniEngineSettings::GPU_PRECISION_UNSPECIFIED);
    EXPECT_THAT(query_settings(s), HasSubstr("backend=0|"));
    EXPECT_THAT(query_settings(s), HasSubstr("|gpu_prec=-1|"));
    EXPECT_THAT(query_settings(s), HasSubstr("|npu_fallback=0"));
  }
  {
    OmniEngineSettings s;
    s.set_backend(OmniEngineSettings::BACKEND_CPU);
    s.set_gpu_precision(OmniEngineSettings::GPU_PRECISION_FP16);
    s.set_npu_allow_cpu_fallback(false);
    EXPECT_THAT(query_settings(s), HasSubstr("backend=0|"));
    EXPECT_THAT(query_settings(s), HasSubstr("|gpu_prec=1|"));
    EXPECT_THAT(query_settings(s), HasSubstr("|npu_fallback=0"));
  }
  {
    OmniEngineSettings s;
    s.set_backend(OmniEngineSettings::BACKEND_NPU);
    s.set_gpu_precision(OmniEngineSettings::GPU_PRECISION_FP32);
    EXPECT_THAT(query_settings(s), HasSubstr("backend=2|"));
    EXPECT_THAT(query_settings(s), HasSubstr("|gpu_prec=2|"));
  }
}

// =============================================================================
// End-to-End Task Pipelines (SessionConfig + Metadata + Custom Any + Outputs)
// =============================================================================

TEST(OmniCApiTest, AsrPipelineConfigMetadataCustomAnyAndTextOutput) {
  Speech2TextSessionConfig cfg;
  cfg.set_language("ko-KR");
  cfg.set_overlap_ratio(0.25f);
  cfg.set_text_merger_type(
      Speech2TextSessionConfig::TEXT_MERGER_TYPE_TIMESTAMP);

  Speech2TextMetadata meta;
  meta.set_sample_rate_hz(16000);
  meta.set_input_milliseconds(5000);
  meta.set_vocab_size(51865);
  auto* custom = meta.mutable_asr_model_type()->mutable_custom_model();
  custom->set_type_url("type.googleapis.com/example.CustomAsr");
  custom->set_value("asr_blob");

  EnginePtr engine = MakeEngine("fake-asr", nullptr, PackAndSerializeAny(cfg),
                                PackAndSerializeAny(meta));
  InputSourcePtr source = MakeInputSource();
  SessionPtr session = MakeSession(engine.get(), source.get());

  LiteRtOmniOutput* raw_out = reinterpret_cast<LiteRtOmniOutput*>(0x1);
  EXPECT_EQ(litert_omni_session_process_next(session.get(), &raw_out),
            kLiteRtOmniStatusNotFound);
  EXPECT_EQ(raw_out, nullptr);

  // Verify metadata + opaque custom_model Any round-trip via "__meta__".
  ASSERT_EQ(litert_omni_input_source_push_text(source.get(), "__meta__", 8),
            kLiteRtOmniStatusOk);
  {
    ASSERT_EQ(litert_omni_session_process_next(session.get(), &raw_out),
              kLiteRtOmniStatusOk);
    OutputPtr meta_out(raw_out, &litert_omni_output_delete);
    const char* meta_text = nullptr;
    const char* meta_unconfirmed = nullptr;
    ASSERT_EQ(litert_omni_output_get_text(meta_out.get(), &meta_text,
                                          &meta_unconfirmed),
              kLiteRtOmniStatusOk);
    EXPECT_STREQ(meta_text,
                 "sr=16000|ms=5000|vocab=51865|"
                 "custom=type.googleapis.com/example.CustomAsr:asr_blob");
  }

  // Push default audio metadata (NULL, 0 -> 16000 Hz, 1 ch).
  ASSERT_EQ(
      litert_omni_input_source_push_audio_metadata(source.get(), nullptr, 0),
      kLiteRtOmniStatusOk);
  const float samples[] = {0.1f, 0.2f, 0.3f, 0.4f};
  ASSERT_EQ(litert_omni_input_source_push_audio(source.get(), samples, 4),
            kLiteRtOmniStatusOk);
  ASSERT_EQ(litert_omni_input_source_push_end_of_input(source.get()),
            kLiteRtOmniStatusOk);

  ASSERT_EQ(litert_omni_session_process_next(session.get(), &raw_out),
            kLiteRtOmniStatusOk);
  OutputPtr out(raw_out, &litert_omni_output_delete);

  LiteRtOmniOutputType type = kLiteRtOmniOutputTypeEndOfOutput;
  ASSERT_EQ(litert_omni_output_get_type(out.get(), &type), kLiteRtOmniStatusOk);
  EXPECT_EQ(type, kLiteRtOmniOutputTypeText);

  const char* confirmed = nullptr;
  const char* unconfirmed = nullptr;
  ASSERT_EQ(litert_omni_output_get_text(out.get(), &confirmed, &unconfirmed),
            kLiteRtOmniStatusOk);
  EXPECT_STREQ(confirmed, "asr:4@16000Hz/1ch");
  EXPECT_STREQ(unconfirmed, "lang=ko-KR|overlap=0.25|merger=2");

  // Wrong-variant accessors on TextOutput must return InvalidArgument, NULL
  // all pointer out-params, and leave all size_t out-params untouched.
  const float* audio_ptr = reinterpret_cast<const float*>(0x1);
  size_t num_samples = 999;
  const uint8_t* meta_ptr = reinterpret_cast<const uint8_t*>(0x1);
  size_t meta_size = 999;
  const uint8_t* img_ptr = reinterpret_cast<const uint8_t*>(0x1);
  size_t num_bytes = 999;

  EXPECT_EQ(litert_omni_output_get_audio(out.get(), &audio_ptr, &num_samples,
                                         &meta_ptr, &meta_size),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(audio_ptr, nullptr);
  EXPECT_EQ(num_samples, 999u);
  EXPECT_EQ(meta_ptr, nullptr);
  EXPECT_EQ(meta_size, 999u);

  meta_ptr = reinterpret_cast<const uint8_t*>(0x1);
  EXPECT_EQ(litert_omni_output_get_image(out.get(), &img_ptr, &num_bytes,
                                         &meta_ptr, &meta_size),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(img_ptr, nullptr);
  EXPECT_EQ(num_bytes, 999u);
  EXPECT_EQ(meta_ptr, nullptr);
  EXPECT_EQ(meta_size, 999u);

  EXPECT_EQ(litert_omni_session_process_next(session.get(), &raw_out),
            kLiteRtOmniStatusOutOfRange);
  EXPECT_EQ(raw_out, nullptr);

  ASSERT_EQ(litert_omni_session_flush(session.get(), &raw_out),
            kLiteRtOmniStatusOk);
  OutputPtr flushed(raw_out, &litert_omni_output_delete);
  ASSERT_EQ(litert_omni_output_get_type(flushed.get(), &type),
            kLiteRtOmniStatusOk);
  EXPECT_EQ(type, kLiteRtOmniOutputTypeEndOfOutput);
}

TEST(OmniCApiTest, TtsPipelineConfigMetadataCustomAnyAndAudioOutput) {
  Text2SpeechSessionConfig cfg;
  cfg.set_language("en-US");
  cfg.set_voice("af_heart");
  cfg.mutable_text_chunk_config()->add_delimiters(".");
  cfg.mutable_text_chunk_config()->add_delimiters("!");
  cfg.mutable_text_chunk_config()->set_include_delimiter(true);
  cfg.mutable_text_chunk_config()->set_max_buffer_size(128);

  Text2SpeechMetadata meta;
  meta.set_output_sample_rate(24000);
  meta.add_supported_languages("en-US");
  meta.add_supported_languages("ja-JP");
  auto* custom = meta.mutable_tts_model_type()->mutable_custom_model();
  custom->set_type_url("type.googleapis.com/example.CustomTts");
  custom->set_value("tts_blob");

  EnginePtr engine = MakeEngine("fake-tts", nullptr, PackAndSerializeAny(cfg),
                                PackAndSerializeAny(meta));
  InputSourcePtr source = MakeInputSource();
  SessionPtr session = MakeSession(engine.get(), source.get());

  ASSERT_EQ(litert_omni_input_source_push_text(source.get(), "__config__", 10),
            kLiteRtOmniStatusOk);
  ASSERT_EQ(litert_omni_input_source_push_text(source.get(), "hello", 5),
            kLiteRtOmniStatusOk);
  ASSERT_EQ(litert_omni_input_source_push_end_of_input(source.get()),
            kLiteRtOmniStatusOk);

  LiteRtOmniOutput* raw_out = nullptr;
  ASSERT_EQ(litert_omni_session_process_next(session.get(), &raw_out),
            kLiteRtOmniStatusOk);
  {
    OutputPtr cfg_out(raw_out, &litert_omni_output_delete);
    const char* cfg_text = nullptr;
    const char* meta_text = nullptr;
    ASSERT_EQ(litert_omni_output_get_text(cfg_out.get(), &cfg_text, &meta_text),
              kLiteRtOmniStatusOk);
    EXPECT_STREQ(cfg_text,
                 "lang=en-US|voice=af_heart|delims=.,!|inc=1|maxbuf=128");
    EXPECT_STREQ(meta_text,
                 "out_sr=24000|langs=en-US,ja-JP|"
                 "custom=type.googleapis.com/example.CustomTts:tts_blob");
  }

  ASSERT_EQ(litert_omni_session_process_next(session.get(), &raw_out),
            kLiteRtOmniStatusOk);
  OutputPtr out(raw_out, &litert_omni_output_delete);

  LiteRtOmniOutputType type = kLiteRtOmniOutputTypeEndOfOutput;
  ASSERT_EQ(litert_omni_output_get_type(out.get(), &type), kLiteRtOmniStatusOk);
  EXPECT_EQ(type, kLiteRtOmniOutputTypeAudio);

  const float* samples = nullptr;
  size_t num_samples = 0;
  const uint8_t* meta_bytes = nullptr;
  size_t meta_size = 0;
  ASSERT_EQ(litert_omni_output_get_audio(out.get(), &samples, &num_samples,
                                         &meta_bytes, &meta_size),
            kLiteRtOmniStatusOk);
  ASSERT_NE(samples, nullptr);
  EXPECT_EQ(num_samples, 5u);
  EXPECT_FLOAT_EQ(samples[0], 0.1f);
  EXPECT_FLOAT_EQ(samples[4], 0.5f);

  OmniAudioOutputMetadata out_meta =
      ParseAudioOutputMetadata(meta_bytes, meta_size);
  EXPECT_TRUE(out_meta.has_sample_rate_hz());
  EXPECT_EQ(out_meta.sample_rate_hz(), 24000);
  EXPECT_TRUE(out_meta.has_num_samples());
  EXPECT_EQ(out_meta.num_samples(), 5u);

  const char* confirmed = "sentinel";
  const char* unconfirmed = "sentinel2";
  EXPECT_EQ(litert_omni_output_get_text(out.get(), &confirmed, &unconfirmed),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(confirmed, nullptr);
  EXPECT_EQ(unconfirmed, nullptr);
}

TEST(OmniCApiTest, T2iPipelineConfigMetadataCustomAnyAndOverride) {
  Text2ImageSessionConfig cfg;
  cfg.set_width(2);
  cfg.set_height(3);
  cfg.set_num_inference_steps(7);
  cfg.set_seed(0x0213);

  Text2ImageMetadata meta;
  auto* custom = meta.mutable_image_gen_model_type()->mutable_custom_model();
  custom->set_type_url("type.googleapis.com/example.CustomT2i");
  custom->set_value("t2i_blob");

  EnginePtr engine = MakeEngine("fake-t2i", nullptr, PackAndSerializeAny(cfg),
                                PackAndSerializeAny(meta));
  InputSourcePtr source = MakeInputSource();
  SessionPtr session = MakeSession(engine.get(), source.get());

  ASSERT_EQ(litert_omni_input_source_push_text(source.get(), "__meta__", 8),
            kLiteRtOmniStatusOk);
  ASSERT_EQ(litert_omni_input_source_push_text(source.get(), "from_config", 11),
            kLiteRtOmniStatusOk);
  OmniImageGenInputMetadata override_meta;
  override_meta.set_width(3);
  override_meta.set_height(2);
  override_meta.set_num_inference_steps(5);
  override_meta.set_seed(0x0164);
  ASSERT_EQ(PushImageGenMetadata(source.get(), override_meta),
            kLiteRtOmniStatusOk);
  ASSERT_EQ(litert_omni_input_source_push_text(source.get(), "from_meta", 9),
            kLiteRtOmniStatusOk);
  ASSERT_EQ(litert_omni_input_source_push_end_of_input(source.get()),
            kLiteRtOmniStatusOk);

  LiteRtOmniOutput* raw_out = nullptr;
  ASSERT_EQ(litert_omni_session_process_next(session.get(), &raw_out),
            kLiteRtOmniStatusOk);
  {
    OutputPtr meta_out(raw_out, &litert_omni_output_delete);
    const char* meta_text = nullptr;
    const char* meta_unconfirmed = nullptr;
    ASSERT_EQ(litert_omni_output_get_text(meta_out.get(), &meta_text,
                                          &meta_unconfirmed),
              kLiteRtOmniStatusOk);
    EXPECT_STREQ(
        meta_text,
        "model_case=100|custom=type.googleapis.com/example.CustomT2i:t2i_blob");
  }

  // Output 1 (config values).
  ASSERT_EQ(litert_omni_session_process_next(session.get(), &raw_out),
            kLiteRtOmniStatusOk);
  {
    OutputPtr out1(raw_out, &litert_omni_output_delete);
    LiteRtOmniOutputType type = kLiteRtOmniOutputTypeEndOfOutput;
    ASSERT_EQ(litert_omni_output_get_type(out1.get(), &type),
              kLiteRtOmniStatusOk);
    EXPECT_EQ(type, kLiteRtOmniOutputTypeImage);
    const uint8_t* data = nullptr;
    size_t num_bytes = 0;
    const uint8_t* meta_bytes = nullptr;
    size_t meta_size = 0;
    ASSERT_EQ(litert_omni_output_get_image(out1.get(), &data, &num_bytes,
                                           &meta_bytes, &meta_size),
              kLiteRtOmniStatusOk);
    ASSERT_NE(data, nullptr);
    EXPECT_EQ(num_bytes, 18u);
    EXPECT_EQ(data[0], 7);
    EXPECT_EQ(data[1], 0x13);
    EXPECT_EQ(data[2], 0x02);

    OmniImageOutputMetadata out_meta =
        ParseImageOutputMetadata(meta_bytes, meta_size);
    EXPECT_EQ(out_meta.width(), 2);
    EXPECT_EQ(out_meta.height(), 3);
    EXPECT_EQ(out_meta.channels(), 3);
    EXPECT_EQ(out_meta.num_bytes(), 18u);
  }

  // Output 2 (metadata override).
  ASSERT_EQ(litert_omni_session_process_next(session.get(), &raw_out),
            kLiteRtOmniStatusOk);
  {
    OutputPtr out2(raw_out, &litert_omni_output_delete);
    const uint8_t* data = nullptr;
    size_t num_bytes = 0;
    const uint8_t* meta_bytes = nullptr;
    size_t meta_size = 0;
    ASSERT_EQ(litert_omni_output_get_image(out2.get(), &data, &num_bytes,
                                           &meta_bytes, &meta_size),
              kLiteRtOmniStatusOk);
    ASSERT_NE(data, nullptr);
    EXPECT_EQ(num_bytes, 18u);
    EXPECT_EQ(data[0], 5);
    EXPECT_EQ(data[1], 0x64);
    EXPECT_EQ(data[2], 0x01);

    OmniImageOutputMetadata out_meta =
        ParseImageOutputMetadata(meta_bytes, meta_size);
    EXPECT_EQ(out_meta.width(), 3);
    EXPECT_EQ(out_meta.height(), 2);
    EXPECT_EQ(out_meta.channels(), 3);
    EXPECT_EQ(out_meta.num_bytes(), 18u);
  }
}

TEST(OmniCApiTest, Any2AnyConfigMetadataAllSevenInputsAllFiveOutputsAndReset) {
  Any2AnySessionConfig cfg;
  cfg.set_generate_audio(true);
  cfg.set_voice("chelsie");
  cfg.set_language("en-US");
  cfg.set_max_new_tokens(64);
  cfg.set_max_tts_tokens(128);
  cfg.set_temperature(0.75f);
  cfg.set_top_p(0.90f);
  cfg.set_top_k(40);
  cfg.set_tts_temperature(0.60f);
  cfg.set_tts_top_p(0.85f);
  cfg.set_tts_top_k(30);
  cfg.set_system_prompt("sys_hint");
  cfg.set_generate_image(true);
  cfg.set_cfg_weight(4.50f);
  cfg.set_image_temperature(1.25f);
  cfg.set_seed(98765);

  Any2AnyMetadata meta;
  meta.set_input_sample_rate_hz(16000);
  meta.set_output_sample_rate_hz(24000);
  meta.set_system_prompt("meta_sys");
  auto* custom = meta.mutable_any2any_model_type()->mutable_custom_model();
  custom->set_type_url("type.googleapis.com/example.CustomOmni");
  custom->set_value("omni_blob");

  EnginePtr engine =
      MakeEngine("fake-any2any", nullptr, PackAndSerializeAny(cfg),
                 PackAndSerializeAny(meta));
  InputSourcePtr source = MakeInputSource();
  SessionPtr session = MakeSession(engine.get(), source.get());

  ASSERT_EQ(litert_omni_input_source_push_text(source.get(), "__config__", 10),
            kLiteRtOmniStatusOk);
  {
    LiteRtOmniOutput* raw_out = nullptr;
    ASSERT_EQ(litert_omni_session_process_next(session.get(), &raw_out),
              kLiteRtOmniStatusOk);
    OutputPtr cfg_out(raw_out, &litert_omni_output_delete);
    const char* cfg_text = nullptr;
    const char* meta_text = nullptr;
    ASSERT_EQ(litert_omni_output_get_text(cfg_out.get(), &cfg_text, &meta_text),
              kLiteRtOmniStatusOk);
    EXPECT_STREQ(cfg_text,
                 "gen_audio=1|voice=chelsie|lang=en-US|max_new=64|max_tts=128|"
                 "temp=0.75|top_p=0.90|top_k=40|tts_temp=0.60|tts_top_p=0.85|"
                 "tts_top_k=30|sys=sys_hint|gen_img=1|cfg=4.50|img_temp=1.25|"
                 "seed=98765");
    EXPECT_STREQ(meta_text,
                 "in_sr=16000|out_sr=24000|sys=meta_sys|"
                 "custom=type.googleapis.com/example.CustomOmni:omni_blob");
  }

  // Push all 7 input types:
  // 1. AudioInputMetadata, 2. AudioInput
  OmniAudioInputMetadata audio_meta;
  audio_meta.set_sample_rate_hz(22050);
  audio_meta.set_num_channels(2);
  ASSERT_EQ(PushAudioMetadata(source.get(), audio_meta), kLiteRtOmniStatusOk);
  const float pcm[] = {0.5f, -0.5f};
  ASSERT_EQ(litert_omni_input_source_push_audio(source.get(), pcm, 2),
            kLiteRtOmniStatusOk);

  // 3. ImageInput (encoded + raw RGB888)
  const uint8_t encoded_img[] = {0x89, 0x50, 0x4E, 0x47};
  ASSERT_EQ(litert_omni_input_source_push_image(source.get(), encoded_img, 4,
                                                nullptr, 0),
            kLiteRtOmniStatusOk);
  OmniImageInputMetadata explicit_encoded_meta;
  explicit_encoded_meta.set_width(0);
  explicit_encoded_meta.set_height(0);
  ASSERT_EQ(
      PushImageWithMeta(source.get(), encoded_img, 4, explicit_encoded_meta),
      kLiteRtOmniStatusOk);
  const uint8_t raw_rgb[6] = {1, 2, 3, 4, 5, 6};
  OmniImageInputMetadata raw_default_ch_meta;
  raw_default_ch_meta.set_width(2);
  raw_default_ch_meta.set_height(1);
  ASSERT_EQ(PushImageWithMeta(source.get(), raw_rgb, 6, raw_default_ch_meta),
            kLiteRtOmniStatusOk);
  OmniImageInputMetadata raw_explicit_meta;
  raw_explicit_meta.set_width(2);
  raw_explicit_meta.set_height(1);
  raw_explicit_meta.set_channels(3);
  ASSERT_EQ(PushImageWithMeta(source.get(), raw_rgb, 6, raw_explicit_meta),
            kLiteRtOmniStatusOk);

  // 4. ImageGenInputMetadata: default (NULL/0 -> has_explicit_seed=0),
  //    explicit seed=0 (has_explicit_seed=1), unset seed with explicit width
  //    (has_explicit_seed=0), and full explicit metadata (has_explicit_seed=1).
  ASSERT_EQ(litert_omni_input_source_push_image_gen_metadata(source.get(),
                                                             nullptr, 0),
            kLiteRtOmniStatusOk);
  OmniImageGenInputMetadata zero_seed_meta;
  zero_seed_meta.set_seed(0);
  ASSERT_EQ(PushImageGenMetadata(source.get(), zero_seed_meta),
            kLiteRtOmniStatusOk);
  OmniImageGenInputMetadata unset_seed_meta;
  unset_seed_meta.set_width(128);
  ASSERT_EQ(PushImageGenMetadata(source.get(), unset_seed_meta),
            kLiteRtOmniStatusOk);
  OmniImageGenInputMetadata gen_meta;
  gen_meta.set_width(64);
  gen_meta.set_height(64);
  gen_meta.set_num_inference_steps(8);
  gen_meta.set_seed(777);
  ASSERT_EQ(PushImageGenMetadata(source.get(), gen_meta), kLiteRtOmniStatusOk);

  // 5. TextInput (produces Text + Audio + Image)
  ASSERT_EQ(litert_omni_input_source_push_text(source.get(), "hi", 2),
            kLiteRtOmniStatusOk);
  // 6. EndOfInputTurn (produces EndOfOutputTurn)
  ASSERT_EQ(litert_omni_input_source_push_end_of_input_turn(source.get()),
            kLiteRtOmniStatusOk);
  // 7. EndOfInput
  ASSERT_EQ(litert_omni_input_source_push_end_of_input(source.get()),
            kLiteRtOmniStatusOk);

  std::vector<LiteRtOmniOutputType> types;
  std::vector<std::string> texts;
  while (true) {
    LiteRtOmniOutput* raw_out = nullptr;
    LiteRtOmniStatusCode status =
        litert_omni_session_process_next(session.get(), &raw_out);
    if (status == kLiteRtOmniStatusOutOfRange) {
      EXPECT_EQ(raw_out, nullptr);
      break;
    }
    ASSERT_EQ(status, kLiteRtOmniStatusOk);
    OutputPtr out(raw_out, &litert_omni_output_delete);
    LiteRtOmniOutputType t = kLiteRtOmniOutputTypeEndOfOutput;
    ASSERT_EQ(litert_omni_output_get_type(out.get(), &t), kLiteRtOmniStatusOk);
    types.push_back(t);
    if (t == kLiteRtOmniOutputTypeText) {
      const char* s = nullptr;
      const char* unused_unconfirmed = nullptr;
      ASSERT_EQ(litert_omni_output_get_text(out.get(), &s, &unused_unconfirmed),
                kLiteRtOmniStatusOk);
      texts.emplace_back(s);
    }
  }
  EXPECT_THAT(
      types, ElementsAre(kLiteRtOmniOutputTypeText,  // audio
                         kLiteRtOmniOutputTypeText,  // encoded image (NULL)
                         kLiteRtOmniOutputTypeText,  // encoded image (0x0)
                         kLiteRtOmniOutputTypeText,  // raw image (default ch)
                         kLiteRtOmniOutputTypeText,  // raw image (explicit ch)
                         kLiteRtOmniOutputTypeText,  // default imggen meta
                         kLiteRtOmniOutputTypeText,  // explicit seed=0
                         kLiteRtOmniOutputTypeText,  // unset seed, width=128
                         kLiteRtOmniOutputTypeText,  // explicit imggen meta
                         kLiteRtOmniOutputTypeText,  // echo:hi
                         kLiteRtOmniOutputTypeAudio, kLiteRtOmniOutputTypeImage,
                         kLiteRtOmniOutputTypeEndOfOutputTurn));
  EXPECT_THAT(
      texts,
      ElementsAre("audio:2@22050Hz/2ch", "image:0x0x3:4", "image:0x0x3:4",
                  "image:2x1x3:6", "image:2x1x3:6", "imggen:512x512:4:42:0",
                  "imggen:512x512:4:0:1", "imggen:128x512:4:42:0",
                  "imggen:64x64:8:777:1", "echo:hi"));

  // Reset session and run a second turn.
  ASSERT_EQ(litert_omni_session_reset(session.get()), kLiteRtOmniStatusOk);
  ASSERT_EQ(litert_omni_input_source_push_text(source.get(), "second", 6),
            kLiteRtOmniStatusOk);
  ASSERT_EQ(litert_omni_input_source_push_end_of_input(source.get()),
            kLiteRtOmniStatusOk);
  LiteRtOmniOutput* raw_out = nullptr;
  ASSERT_EQ(litert_omni_session_process_next(session.get(), &raw_out),
            kLiteRtOmniStatusOk);
  OutputPtr out2(raw_out, &litert_omni_output_delete);
  const char* confirmed = nullptr;
  const char* unused_unconfirmed = nullptr;
  ASSERT_EQ(
      litert_omni_output_get_text(out2.get(), &confirmed, &unused_unconfirmed),
      kLiteRtOmniStatusOk);
  EXPECT_STREQ(confirmed, "echo:second");
}

// =============================================================================
// InputSource Proto Validation, Capacity Guards & Reset Tests
// =============================================================================

TEST(OmniCApiTest, InputSourceProtoValidationCapacityGuardsAndReset) {
  EXPECT_EQ(litert_omni_input_source_create(nullptr),
            kLiteRtOmniStatusInvalidArgument);
  InputSourcePtr source = MakeInputSource();

  const uint8_t sample_bytes[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  const uint8_t corrupt[] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                             0xFF, 0xFF, 0xFF, 0xFF, 0x01};
  const size_t over_int_max =
      static_cast<size_t>(std::numeric_limits<int>::max()) + 1;

  // NULL source checks on every input_source function.
  EXPECT_EQ(litert_omni_input_source_push_text(nullptr, "a", 1),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_input_source_push_audio_metadata(nullptr, nullptr, 0),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_input_source_push_audio(nullptr, nullptr, 0),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(
      litert_omni_input_source_push_image(nullptr, sample_bytes, 4, nullptr, 0),
      kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(
      litert_omni_input_source_push_image_gen_metadata(nullptr, nullptr, 0),
      kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_input_source_push_end_of_input_turn(nullptr),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_input_source_push_end_of_input(nullptr),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_input_source_reset(nullptr),
            kLiteRtOmniStatusInvalidArgument);

  // Audio metadata proto validation.
  EXPECT_EQ(
      litert_omni_input_source_push_audio_metadata(source.get(), nullptr, 4),
      kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_input_source_push_audio_metadata(
                source.get(), sample_bytes, over_int_max),
            kLiteRtOmniStatusOutOfRange);
  EXPECT_EQ(litert_omni_input_source_push_audio_metadata(source.get(), corrupt,
                                                         sizeof(corrupt)),
            kLiteRtOmniStatusInvalidArgument);
  {
    OmniAudioInputMetadata bad;
    bad.set_sample_rate_hz(0);
    EXPECT_EQ(PushAudioMetadata(source.get(), bad),
              kLiteRtOmniStatusInvalidArgument);
  }
  {
    OmniAudioInputMetadata bad;
    bad.set_sample_rate_hz(-1);
    EXPECT_EQ(PushAudioMetadata(source.get(), bad),
              kLiteRtOmniStatusInvalidArgument);
  }
  {
    OmniAudioInputMetadata bad;
    bad.set_num_channels(0);
    EXPECT_EQ(PushAudioMetadata(source.get(), bad),
              kLiteRtOmniStatusInvalidArgument);
  }
  {
    OmniAudioInputMetadata bad;
    bad.set_num_channels(-2);
    EXPECT_EQ(PushAudioMetadata(source.get(), bad),
              kLiteRtOmniStatusInvalidArgument);
  }

  // Image push & proto validation.
  EXPECT_EQ(
      litert_omni_input_source_push_image(source.get(), nullptr, 4, nullptr, 0),
      kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_input_source_push_image(source.get(), sample_bytes, 0,
                                                nullptr, 0),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_input_source_push_image(source.get(), sample_bytes, 4,
                                                nullptr, 4),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_input_source_push_image(source.get(), sample_bytes, 4,
                                                sample_bytes, over_int_max),
            kLiteRtOmniStatusOutOfRange);
  EXPECT_EQ(litert_omni_input_source_push_image(source.get(), sample_bytes, 4,
                                                corrupt, sizeof(corrupt)),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_input_source_push_image(
                source.get(), sample_bytes, std::numeric_limits<size_t>::max(),
                nullptr, 0),
            kLiteRtOmniStatusOutOfRange);
  {
    OmniImageInputMetadata bad;
    bad.set_width(-1);
    bad.set_height(2);
    EXPECT_EQ(PushImageWithMeta(source.get(), sample_bytes, 12, bad),
              kLiteRtOmniStatusInvalidArgument);
  }
  {
    OmniImageInputMetadata bad;
    bad.set_width(2);
    bad.set_height(-1);
    EXPECT_EQ(PushImageWithMeta(source.get(), sample_bytes, 12, bad),
              kLiteRtOmniStatusInvalidArgument);
  }
  {
    OmniImageInputMetadata bad;
    bad.set_width(2);
    bad.set_height(0);
    EXPECT_EQ(PushImageWithMeta(source.get(), sample_bytes, 12, bad),
              kLiteRtOmniStatusInvalidArgument);
  }
  {
    OmniImageInputMetadata bad;
    bad.set_width(0);
    bad.set_height(2);
    EXPECT_EQ(PushImageWithMeta(source.get(), sample_bytes, 12, bad),
              kLiteRtOmniStatusInvalidArgument);
  }
  {
    OmniImageInputMetadata bad;
    bad.set_width(2);
    bad.set_height(2);
    bad.set_channels(0);
    EXPECT_EQ(PushImageWithMeta(source.get(), sample_bytes, 12, bad),
              kLiteRtOmniStatusInvalidArgument);
  }
  {
    OmniImageInputMetadata bad;
    bad.set_width(2);
    bad.set_height(2);
    bad.set_channels(3);
    EXPECT_EQ(PushImageWithMeta(source.get(), sample_bytes, 5, bad),
              kLiteRtOmniStatusInvalidArgument);
  }
  {
    OmniImageInputMetadata overflow_meta;
    overflow_meta.set_width(std::numeric_limits<int32_t>::max());
    overflow_meta.set_height(std::numeric_limits<int32_t>::max());
    overflow_meta.set_channels(5);
    EXPECT_EQ(PushImageWithMeta(source.get(), sample_bytes, 12, overflow_meta),
              kLiteRtOmniStatusOutOfRange);
  }
  {
    OmniImageInputMetadata exceeds_capacity;
    exceeds_capacity.set_width(std::numeric_limits<int32_t>::max());
    exceeds_capacity.set_height(std::numeric_limits<int32_t>::max());
    exceeds_capacity.set_channels(3);
    EXPECT_EQ(
        PushImageWithMeta(source.get(), sample_bytes, 12, exceeds_capacity),
        kLiteRtOmniStatusOutOfRange);
  }

  // ImageGen metadata proto validation.
  EXPECT_EQ(litert_omni_input_source_push_image_gen_metadata(source.get(),
                                                             nullptr, 4),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_input_source_push_image_gen_metadata(
                source.get(), sample_bytes, over_int_max),
            kLiteRtOmniStatusOutOfRange);
  EXPECT_EQ(litert_omni_input_source_push_image_gen_metadata(
                source.get(), corrupt, sizeof(corrupt)),
            kLiteRtOmniStatusInvalidArgument);
  {
    OmniImageGenInputMetadata bad;
    bad.set_width(0);
    EXPECT_EQ(PushImageGenMetadata(source.get(), bad),
              kLiteRtOmniStatusInvalidArgument);
  }
  {
    OmniImageGenInputMetadata bad;
    bad.set_height(-4);
    EXPECT_EQ(PushImageGenMetadata(source.get(), bad),
              kLiteRtOmniStatusInvalidArgument);
  }
  {
    OmniImageGenInputMetadata bad;
    bad.set_num_inference_steps(0);
    EXPECT_EQ(PushImageGenMetadata(source.get(), bad),
              kLiteRtOmniStatusInvalidArgument);
  }
  {
    OmniImageGenInputMetadata bad;
    bad.set_seed(-1);
    EXPECT_EQ(PushImageGenMetadata(source.get(), bad),
              kLiteRtOmniStatusInvalidArgument);
  }
  {
    OmniImageGenInputMetadata zero_seed;
    zero_seed.set_seed(0);
    EXPECT_EQ(PushImageGenMetadata(source.get(), zero_seed),
              kLiteRtOmniStatusOk);
  }

  // Text & audio NULL/length and max_size() guards.
  EXPECT_EQ(litert_omni_input_source_push_text(source.get(), nullptr, 1),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_input_source_push_text(source.get(), nullptr, 0),
            kLiteRtOmniStatusOk);
  EXPECT_EQ(litert_omni_input_source_push_audio(source.get(), nullptr, 1),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_input_source_push_audio(source.get(), nullptr, 0),
            kLiteRtOmniStatusOk);

  const char dummy_char = 'x';
  const float dummy_float = 0.0f;
  EXPECT_EQ(litert_omni_input_source_push_text(
                source.get(), &dummy_char, std::numeric_limits<size_t>::max()),
            kLiteRtOmniStatusOutOfRange);
  EXPECT_EQ(litert_omni_input_source_push_audio(
                source.get(), &dummy_float, std::numeric_limits<size_t>::max()),
            kLiteRtOmniStatusOutOfRange);

  // Push end-of-input, reset clears queue, and subsequent push succeeds.
  ASSERT_EQ(litert_omni_input_source_push_end_of_input(source.get()),
            kLiteRtOmniStatusOk);
  ASSERT_EQ(litert_omni_input_source_reset(source.get()), kLiteRtOmniStatusOk);
  EXPECT_EQ(litert_omni_input_source_push_text(source.get(), "ok", 2),
            kLiteRtOmniStatusOk);

  litert_omni_input_source_delete(nullptr);
}

// =============================================================================
// Async Collector Helper (Always Declared Before SessionPtr)
// =============================================================================

struct StreamCollector {
  absl::Mutex mutex;
  std::vector<std::string> texts;
  std::vector<size_t> audio_sample_counts;
  std::vector<size_t> image_byte_counts;
  int final_count = 0;
  int post_final_chunks = 0;
  LiteRtOmniStatusCode final_status = kLiteRtOmniStatusUnknown;
  std::string final_error;
  bool has_final_error = false;
  absl::Notification done;
  absl::Notification first_chunk_received;
  absl::Notification* pause_on_first_chunk = nullptr;
};

void CollectStreamCallback(void* callback_data,
                           const LiteRtOmniStreamChunk* chunk) {
  auto* collector = static_cast<StreamCollector*>(callback_data);
  bool is_final = false;
  EXPECT_EQ(litert_omni_stream_chunk_is_final(chunk, &is_final),
            kLiteRtOmniStatusOk);
  LiteRtOmniStatusCode status = kLiteRtOmniStatusUnknown;
  EXPECT_EQ(litert_omni_stream_chunk_get_status_code(chunk, &status),
            kLiteRtOmniStatusOk);
  const char* error_msg = nullptr;
  EXPECT_EQ(litert_omni_stream_chunk_get_error(chunk, &error_msg),
            kLiteRtOmniStatusOk);
  const LiteRtOmniOutput* output = nullptr;
  EXPECT_EQ(litert_omni_stream_chunk_get_output(chunk, &output),
            kLiteRtOmniStatusOk);

  if (is_final) {
    EXPECT_EQ(output, nullptr);
    {
      absl::MutexLock lock(collector->mutex);
      ++collector->final_count;
      collector->final_status = status;
      collector->has_final_error = (error_msg != nullptr);
      if (error_msg != nullptr) {
        collector->final_error = error_msg;
      }
    }
    if (!collector->done.HasBeenNotified()) {
      collector->done.Notify();
    }
    return;
  }

  ASSERT_NE(output, nullptr);
  EXPECT_EQ(status, kLiteRtOmniStatusOk);
  EXPECT_EQ(error_msg, nullptr);

  LiteRtOmniOutputType type = kLiteRtOmniOutputTypeEndOfOutput;
  EXPECT_EQ(litert_omni_output_get_type(output, &type), kLiteRtOmniStatusOk);
  bool is_first = false;
  {
    absl::MutexLock lock(collector->mutex);
    if (collector->final_count > 0) {
      ++collector->post_final_chunks;
    }
    if (type == kLiteRtOmniOutputTypeText) {
      const char* text = nullptr;
      const char* unconfirmed = nullptr;
      EXPECT_EQ(litert_omni_output_get_text(output, &text, &unconfirmed),
                kLiteRtOmniStatusOk);
      if (text != nullptr) {
        collector->texts.emplace_back(text);
      }
    } else if (type == kLiteRtOmniOutputTypeAudio) {
      const float* samples = nullptr;
      size_t num_samples = 0;
      const uint8_t* meta = nullptr;
      size_t meta_size = 0;
      EXPECT_EQ(litert_omni_output_get_audio(output, &samples, &num_samples,
                                             &meta, &meta_size),
                kLiteRtOmniStatusOk);
      collector->audio_sample_counts.push_back(num_samples);
    } else if (type == kLiteRtOmniOutputTypeImage) {
      const uint8_t* bytes = nullptr;
      size_t num_bytes = 0;
      const uint8_t* meta = nullptr;
      size_t meta_size = 0;
      EXPECT_EQ(litert_omni_output_get_image(output, &bytes, &num_bytes, &meta,
                                             &meta_size),
                kLiteRtOmniStatusOk);
      collector->image_byte_counts.push_back(num_bytes);
    }
    if (!collector->first_chunk_received.HasBeenNotified()) {
      is_first = true;
      collector->first_chunk_received.Notify();
    }
  }
  if (is_first && collector->pause_on_first_chunk != nullptr) {
    collector->pause_on_first_chunk->WaitForNotification();
  }
}

// =============================================================================
// Lifetime Invariants & Arbitrary Deletion Order
// =============================================================================

TEST(OmniCApiTest, ArbitraryDeletionOrderAndDoubleBindRejection) {
  EnginePtr engine = MakeEngine("fake-any2any");

  // Case 1: Double-binding the same input source fails with FailedPrecondition.
  {
    InputSourcePtr source = MakeInputSource();
    SessionPtr session1 = MakeSession(engine.get(), source.get());
    LiteRtOmniSession* session2 = reinterpret_cast<LiteRtOmniSession*>(0x1);
    EXPECT_EQ(litert_omni_engine_create_session(engine.get(), source.get(),
                                                &session2),
              kLiteRtOmniStatusFailedPrecondition);
    EXPECT_EQ(session2, nullptr);
  }

  // Case 2: Delete InputSource BEFORE Session -> Session keeps working cleanly.
  {
    InputSourcePtr source = MakeInputSource();
    SessionPtr session = MakeSession(engine.get(), source.get());
    ASSERT_EQ(litert_omni_input_source_push_text(source.get(), "alive", 5),
              kLiteRtOmniStatusOk);
    ASSERT_EQ(litert_omni_input_source_push_end_of_input(source.get()),
              kLiteRtOmniStatusOk);
    source.reset();

    LiteRtOmniOutput* raw_out = nullptr;
    ASSERT_EQ(litert_omni_session_process_next(session.get(), &raw_out),
              kLiteRtOmniStatusOk);
    OutputPtr out(raw_out, &litert_omni_output_delete);
    const char* text = nullptr;
    const char* unconfirmed = nullptr;
    ASSERT_EQ(litert_omni_output_get_text(out.get(), &text, &unconfirmed),
              kLiteRtOmniStatusOk);
    EXPECT_STREQ(text, "echo:alive");
  }

  // Case 3: Delete Session BEFORE InputSource -> further pushes and reset fail
  // cleanly with FailedPrecondition (zero UAF), and deleting source afterwards
  // is safe.
  {
    InputSourcePtr source = MakeInputSource();
    SessionPtr session = MakeSession(engine.get(), source.get());
    session.reset();

    const float sample = 0.0f;
    const uint8_t img[4] = {1, 2, 3, 4};
    EXPECT_EQ(litert_omni_input_source_push_text(source.get(), "late", 4),
              kLiteRtOmniStatusFailedPrecondition);
    EXPECT_EQ(
        litert_omni_input_source_push_audio_metadata(source.get(), nullptr, 0),
        kLiteRtOmniStatusFailedPrecondition);
    EXPECT_EQ(litert_omni_input_source_push_audio(source.get(), &sample, 1),
              kLiteRtOmniStatusFailedPrecondition);
    EXPECT_EQ(
        litert_omni_input_source_push_image(source.get(), img, 4, nullptr, 0),
        kLiteRtOmniStatusFailedPrecondition);
    EXPECT_EQ(litert_omni_input_source_push_image_gen_metadata(source.get(),
                                                               nullptr, 0),
              kLiteRtOmniStatusFailedPrecondition);
    EXPECT_EQ(litert_omni_input_source_push_end_of_input_turn(source.get()),
              kLiteRtOmniStatusFailedPrecondition);
    EXPECT_EQ(litert_omni_input_source_push_end_of_input(source.get()),
              kLiteRtOmniStatusFailedPrecondition);
    EXPECT_EQ(litert_omni_input_source_reset(source.get()),
              kLiteRtOmniStatusFailedPrecondition);
    source.reset();
  }

  // Case 4: Delete Engine BEFORE Session for both wrapped (fake-asr) and direct
  // (fake-any2any) factory-owned ThreadPool models, running process_async after
  // engine deletion.
  for (const char* model : {"fake-asr", "fake-any2any"}) {
    StreamCollector collector;
    EnginePtr temp_engine = MakeEngine(model);
    InputSourcePtr source = MakeInputSource();
    SessionPtr session = MakeSession(temp_engine.get(), source.get());
    temp_engine.reset();

    if (std::strcmp(model, "fake-asr") == 0) {
      const float pcm[] = {0.1f, 0.2f};
      ASSERT_EQ(litert_omni_input_source_push_audio(source.get(), pcm, 2),
                kLiteRtOmniStatusOk);
    } else {
      ASSERT_EQ(litert_omni_input_source_push_text(source.get(), "after", 5),
                kLiteRtOmniStatusOk);
    }
    ASSERT_EQ(litert_omni_input_source_push_end_of_input(source.get()),
              kLiteRtOmniStatusOk);

    ASSERT_EQ(litert_omni_session_process_async(
                  session.get(), &CollectStreamCallback, &collector),
              kLiteRtOmniStatusOk);
    ASSERT_TRUE(
        collector.done.WaitForNotificationWithTimeout(absl::Seconds(5)));
    session.reset();

    absl::MutexLock lock(collector.mutex);
    EXPECT_EQ(collector.final_count, 1);
    EXPECT_EQ(collector.post_final_chunks, 0);
    EXPECT_EQ(collector.final_status, kLiteRtOmniStatusOk);
    if (std::strcmp(model, "fake-asr") == 0) {
      EXPECT_THAT(collector.texts, ElementsAre("asr:2@16000Hz/1ch"));
    } else {
      EXPECT_THAT(collector.texts, ElementsAre("echo:after"));
    }
  }
}

// =============================================================================
// Asynchronous Batch ProcessAsync, Stop/Reset/Reuse & Lifetime Tests
// =============================================================================

TEST(OmniCApiTest, BatchProcessAsyncAcrossAllTaskPipelines) {
  // 1. ASR (Speech2Text) -> text output + reset + second async run.
  {
    StreamCollector collector1;
    StreamCollector collector2;
    EnginePtr engine = MakeEngine("fake-asr");
    InputSourcePtr source = MakeInputSource();
    SessionPtr session = MakeSession(engine.get(), source.get());

    const float pcm1[] = {0.1f, 0.2f};
    ASSERT_EQ(litert_omni_input_source_push_audio(source.get(), pcm1, 2),
              kLiteRtOmniStatusOk);
    ASSERT_EQ(litert_omni_input_source_push_end_of_input(source.get()),
              kLiteRtOmniStatusOk);
    ASSERT_EQ(litert_omni_session_process_async(
                  session.get(), &CollectStreamCallback, &collector1),
              kLiteRtOmniStatusOk);
    ASSERT_TRUE(
        collector1.done.WaitForNotificationWithTimeout(absl::Seconds(5)));

    ASSERT_EQ(litert_omni_session_reset(session.get()), kLiteRtOmniStatusOk);
    const float pcm2[] = {0.3f, 0.4f, 0.5f};
    ASSERT_EQ(litert_omni_input_source_push_audio(source.get(), pcm2, 3),
              kLiteRtOmniStatusOk);
    ASSERT_EQ(litert_omni_input_source_push_end_of_input(source.get()),
              kLiteRtOmniStatusOk);
    ASSERT_EQ(litert_omni_session_process_async(
                  session.get(), &CollectStreamCallback, &collector2),
              kLiteRtOmniStatusOk);
    ASSERT_TRUE(
        collector2.done.WaitForNotificationWithTimeout(absl::Seconds(5)));
    session.reset();

    {
      absl::MutexLock lock(collector1.mutex);
      EXPECT_EQ(collector1.final_count, 1);
      EXPECT_EQ(collector1.final_status, kLiteRtOmniStatusOk);
      EXPECT_FALSE(collector1.has_final_error);
      EXPECT_THAT(collector1.texts, ElementsAre("asr:2@16000Hz/1ch"));
    }
    {
      absl::MutexLock lock(collector2.mutex);
      EXPECT_EQ(collector2.final_count, 1);
      EXPECT_EQ(collector2.final_status, kLiteRtOmniStatusOk);
      EXPECT_FALSE(collector2.has_final_error);
      EXPECT_THAT(collector2.texts, ElementsAre("asr:3@16000Hz/1ch"));
    }
  }

  // 2. TTS (Text2Speech) -> audio output.
  {
    StreamCollector collector;
    EnginePtr engine = MakeEngine("fake-tts");
    InputSourcePtr source = MakeInputSource();
    SessionPtr session = MakeSession(engine.get(), source.get());

    ASSERT_EQ(litert_omni_input_source_push_text(source.get(), "hello", 5),
              kLiteRtOmniStatusOk);
    ASSERT_EQ(litert_omni_input_source_push_end_of_input(source.get()),
              kLiteRtOmniStatusOk);
    ASSERT_EQ(litert_omni_session_process_async(
                  session.get(), &CollectStreamCallback, &collector),
              kLiteRtOmniStatusOk);
    ASSERT_TRUE(
        collector.done.WaitForNotificationWithTimeout(absl::Seconds(5)));
    session.reset();

    absl::MutexLock lock(collector.mutex);
    EXPECT_EQ(collector.final_count, 1);
    EXPECT_EQ(collector.final_status, kLiteRtOmniStatusOk);
    EXPECT_THAT(collector.audio_sample_counts, ElementsAre(5u));
  }

  // 3. T2I (Text2Image) -> image output.
  {
    Text2ImageSessionConfig cfg;
    cfg.set_width(2);
    cfg.set_height(3);
    StreamCollector collector;
    EnginePtr engine =
        MakeEngine("fake-t2i", nullptr, PackAndSerializeAny(cfg));
    InputSourcePtr source = MakeInputSource();
    SessionPtr session = MakeSession(engine.get(), source.get());

    ASSERT_EQ(litert_omni_input_source_push_text(source.get(), "cat", 3),
              kLiteRtOmniStatusOk);
    ASSERT_EQ(litert_omni_input_source_push_end_of_input(source.get()),
              kLiteRtOmniStatusOk);
    ASSERT_EQ(litert_omni_session_process_async(
                  session.get(), &CollectStreamCallback, &collector),
              kLiteRtOmniStatusOk);
    ASSERT_TRUE(
        collector.done.WaitForNotificationWithTimeout(absl::Seconds(5)));
    session.reset();

    absl::MutexLock lock(collector.mutex);
    EXPECT_EQ(collector.final_count, 1);
    EXPECT_EQ(collector.final_status, kLiteRtOmniStatusOk);
    EXPECT_THAT(collector.image_byte_counts, ElementsAre(18u));
  }

  // 4. Any2Any -> multi-chunk text output.
  {
    StreamCollector collector;
    EnginePtr engine = MakeEngine("fake-any2any");
    InputSourcePtr source = MakeInputSource();
    SessionPtr session = MakeSession(engine.get(), source.get());

    ASSERT_EQ(litert_omni_input_source_push_text(source.get(), "one", 3),
              kLiteRtOmniStatusOk);
    ASSERT_EQ(litert_omni_input_source_push_text(source.get(), "two", 3),
              kLiteRtOmniStatusOk);
    ASSERT_EQ(litert_omni_input_source_push_end_of_input(source.get()),
              kLiteRtOmniStatusOk);
    ASSERT_EQ(litert_omni_session_process_async(
                  session.get(), &CollectStreamCallback, &collector),
              kLiteRtOmniStatusOk);
    ASSERT_TRUE(
        collector.done.WaitForNotificationWithTimeout(absl::Seconds(5)));
    session.reset();

    absl::MutexLock lock(collector.mutex);
    EXPECT_EQ(collector.final_count, 1);
    EXPECT_EQ(collector.final_status, kLiteRtOmniStatusOk);
    EXPECT_THAT(collector.texts, ElementsAre("echo:one", "echo:two"));
  }
}

TEST(OmniCApiTest, RestartProcessAsyncImmediatelyAfterTerminalChunk) {
  StreamCollector collector1;
  StreamCollector collector2;
  EnginePtr engine = MakeEngine("fake-any2any");
  InputSourcePtr source = MakeInputSource();
  SessionPtr session = MakeSession(engine.get(), source.get());

  ASSERT_EQ(litert_omni_input_source_push_text(source.get(), "first", 5),
            kLiteRtOmniStatusOk);
  ASSERT_EQ(litert_omni_session_process_async(
                session.get(), &CollectStreamCallback, &collector1),
            kLiteRtOmniStatusOk);
  ASSERT_TRUE(collector1.done.WaitForNotificationWithTimeout(absl::Seconds(5)));

  ASSERT_EQ(litert_omni_input_source_push_text(source.get(), "second", 6),
            kLiteRtOmniStatusOk);
  ASSERT_EQ(litert_omni_input_source_push_end_of_input(source.get()),
            kLiteRtOmniStatusOk);
  ASSERT_EQ(litert_omni_session_process_async(
                session.get(), &CollectStreamCallback, &collector2),
            kLiteRtOmniStatusOk);
  ASSERT_TRUE(collector2.done.WaitForNotificationWithTimeout(absl::Seconds(5)));
  session.reset();

  {
    absl::MutexLock lock(collector1.mutex);
    EXPECT_EQ(collector1.final_count, 1);
    EXPECT_EQ(collector1.post_final_chunks, 0);
    EXPECT_EQ(collector1.final_status, kLiteRtOmniStatusOk);
    EXPECT_THAT(collector1.texts, ElementsAre("echo:first"));
  }
  {
    absl::MutexLock lock(collector2.mutex);
    EXPECT_EQ(collector2.final_count, 1);
    EXPECT_EQ(collector2.post_final_chunks, 0);
    EXPECT_EQ(collector2.final_status, kLiteRtOmniStatusOk);
    EXPECT_THAT(collector2.texts, ElementsAre("echo:second"));
  }
}

TEST(OmniCApiTest, ProcessAsyncAlreadyExistsWhileRunning) {
  StreamCollector collector;
  absl::Notification resume_gate;
  collector.pause_on_first_chunk = &resume_gate;

  EnginePtr engine = MakeEngine("fake-error");
  InputSourcePtr source = MakeInputSource();
  SessionPtr session = MakeSession(engine.get(), source.get());

  ASSERT_EQ(litert_omni_input_source_push_text(source.get(), "slow_stream", 11),
            kLiteRtOmniStatusOk);
  ASSERT_EQ(litert_omni_input_source_push_end_of_input(source.get()),
            kLiteRtOmniStatusOk);

  ASSERT_EQ(litert_omni_session_process_async(
                session.get(), &CollectStreamCallback, &collector),
            kLiteRtOmniStatusOk);
  ASSERT_TRUE(collector.first_chunk_received.WaitForNotificationWithTimeout(
      absl::Seconds(5)));

  EXPECT_EQ(litert_omni_session_process_async(
                session.get(), &CollectStreamCallback, &collector),
            kLiteRtOmniStatusAlreadyExists);
  resume_gate.Notify();

  ASSERT_TRUE(collector.done.WaitForNotificationWithTimeout(absl::Seconds(5)));
  session.reset();

  absl::MutexLock lock(collector.mutex);
  EXPECT_EQ(collector.final_count, 1);
  EXPECT_EQ(collector.final_status, kLiteRtOmniStatusOk);
  EXPECT_EQ(collector.texts.size(), 20u);
  EXPECT_EQ(collector.texts.front(), "chunk_0");
  EXPECT_EQ(collector.texts.back(), "chunk_19");
}

TEST(OmniCApiTest, StopActiveProcessAsyncViaSyncOpsOrDelete) {
  enum class StopOp { kProcessNext, kFlush, kReset, kDelete };
  for (const StopOp op : {StopOp::kProcessNext, StopOp::kFlush, StopOp::kReset,
                          StopOp::kDelete}) {
    StreamCollector collector1;
    StreamCollector collector2;
    EnginePtr engine = MakeEngine("fake-error");
    InputSourcePtr source = MakeInputSource();
    SessionPtr session = MakeSession(engine.get(), source.get());

    ASSERT_EQ(
        litert_omni_input_source_push_text(source.get(), "slow_stream", 11),
        kLiteRtOmniStatusOk);
    ASSERT_EQ(litert_omni_input_source_push_end_of_input(source.get()),
              kLiteRtOmniStatusOk);
    ASSERT_EQ(litert_omni_session_process_async(
                  session.get(), &CollectStreamCallback, &collector1),
              kLiteRtOmniStatusOk);
    ASSERT_TRUE(collector1.first_chunk_received.WaitForNotificationWithTimeout(
        absl::Seconds(5)));

    size_t texts_after_stop = 0;
    int finals_after_stop = 0;
    if (op == StopOp::kProcessNext) {
      LiteRtOmniOutput* raw_out = nullptr;
      LiteRtOmniStatusCode status =
          litert_omni_session_process_next(session.get(), &raw_out);
      EXPECT_THAT(status, AnyOf(kLiteRtOmniStatusOk, kLiteRtOmniStatusNotFound,
                                kLiteRtOmniStatusOutOfRange));
      litert_omni_output_delete(raw_out);
      absl::MutexLock lock(collector1.mutex);
      texts_after_stop = collector1.texts.size();
      finals_after_stop = collector1.final_count;
    } else if (op == StopOp::kFlush) {
      LiteRtOmniOutput* raw_out = nullptr;
      ASSERT_EQ(litert_omni_session_flush(session.get(), &raw_out),
                kLiteRtOmniStatusOk);
      litert_omni_output_delete(raw_out);
      absl::MutexLock lock(collector1.mutex);
      texts_after_stop = collector1.texts.size();
      finals_after_stop = collector1.final_count;
    } else if (op == StopOp::kReset) {
      ASSERT_EQ(litert_omni_session_reset(session.get()), kLiteRtOmniStatusOk);
      {
        absl::MutexLock lock(collector1.mutex);
        texts_after_stop = collector1.texts.size();
        finals_after_stop = collector1.final_count;
      }
      ASSERT_EQ(litert_omni_input_source_push_text(source.get(), "after", 5),
                kLiteRtOmniStatusOk);
      ASSERT_EQ(litert_omni_input_source_push_end_of_input(source.get()),
                kLiteRtOmniStatusOk);
      ASSERT_EQ(litert_omni_session_process_async(
                    session.get(), &CollectStreamCallback, &collector2),
                kLiteRtOmniStatusOk);
      ASSERT_TRUE(
          collector2.done.WaitForNotificationWithTimeout(absl::Seconds(5)));
    } else {
      session.reset();
      absl::MutexLock lock(collector1.mutex);
      texts_after_stop = collector1.texts.size();
      finals_after_stop = collector1.final_count;
    }
    session.reset();

    {
      absl::MutexLock lock(collector1.mutex);
      EXPECT_EQ(collector1.texts.size(), texts_after_stop);
      EXPECT_EQ(collector1.final_count, finals_after_stop);
      EXPECT_LE(collector1.final_count, 1);
      EXPECT_FALSE(collector1.texts.empty());
    }
    if (op == StopOp::kReset) {
      absl::MutexLock lock(collector2.mutex);
      EXPECT_EQ(collector2.final_count, 1);
      EXPECT_EQ(collector2.final_status, kLiteRtOmniStatusOk);
      EXPECT_THAT(collector2.texts, ElementsAre("after"));
    }
  }
}

TEST(OmniCApiTest, DeleteInputSourceDuringActiveAsyncStream) {
  StreamCollector collector;
  absl::Notification resume_gate;
  collector.pause_on_first_chunk = &resume_gate;

  EnginePtr engine = MakeEngine("fake-error");
  InputSourcePtr source = MakeInputSource();
  SessionPtr session = MakeSession(engine.get(), source.get());

  ASSERT_EQ(litert_omni_input_source_push_text(source.get(), "slow_stream", 11),
            kLiteRtOmniStatusOk);
  ASSERT_EQ(litert_omni_input_source_push_end_of_input(source.get()),
            kLiteRtOmniStatusOk);
  ASSERT_EQ(litert_omni_session_process_async(
                session.get(), &CollectStreamCallback, &collector),
            kLiteRtOmniStatusOk);
  ASSERT_TRUE(collector.first_chunk_received.WaitForNotificationWithTimeout(
      absl::Seconds(5)));

  source.reset();
  resume_gate.Notify();

  ASSERT_TRUE(collector.done.WaitForNotificationWithTimeout(absl::Seconds(5)));
  session.reset();

  absl::MutexLock lock(collector.mutex);
  EXPECT_EQ(collector.final_count, 1);
  EXPECT_EQ(collector.final_status, kLiteRtOmniStatusOk);
  EXPECT_EQ(collector.texts.size(), 20u);
}

TEST(OmniCApiTest, ProcessAsyncErrorPropagationAndSyncErrors) {
  // 1. Mid-stream runtime error propagates status code + message via final
  // chunk.
  {
    StreamCollector collector;
    EnginePtr engine = MakeEngine("fake-error");
    InputSourcePtr source = MakeInputSource();
    SessionPtr session = MakeSession(engine.get(), source.get());
    ASSERT_EQ(
        litert_omni_input_source_push_text(source.get(), "emit_then_fail", 14),
        kLiteRtOmniStatusOk);
    ASSERT_EQ(litert_omni_input_source_push_end_of_input(source.get()),
              kLiteRtOmniStatusOk);

    ASSERT_EQ(litert_omni_session_process_async(
                  session.get(), &CollectStreamCallback, &collector),
              kLiteRtOmniStatusOk);
    ASSERT_TRUE(
        collector.done.WaitForNotificationWithTimeout(absl::Seconds(5)));
    session.reset();

    absl::MutexLock lock(collector.mutex);
    EXPECT_EQ(collector.final_count, 1);
    EXPECT_EQ(collector.post_final_chunks, 0);
    EXPECT_EQ(collector.final_status, kLiteRtOmniStatusDataLoss);
    EXPECT_TRUE(collector.has_final_error);
    EXPECT_THAT(collector.final_error,
                HasSubstr("Injected mid-stream failure"));
    EXPECT_THAT(collector.texts, ElementsAre("before_error"));
  }

  // 2. Synchronous ProcessNext error + empty audio/image + EndOfOutput variant.
  {
    EnginePtr engine = MakeEngine("fake-error");
    InputSourcePtr source = MakeInputSource();
    SessionPtr session = MakeSession(engine.get(), source.get());

    ASSERT_EQ(
        litert_omni_input_source_push_text(source.get(), "empty_audio", 11),
        kLiteRtOmniStatusOk);
    ASSERT_EQ(
        litert_omni_input_source_push_text(source.get(), "empty_image", 11),
        kLiteRtOmniStatusOk);
    ASSERT_EQ(
        litert_omni_input_source_push_text(source.get(), "end_of_output", 13),
        kLiteRtOmniStatusOk);
    ASSERT_EQ(
        litert_omni_input_source_push_text(source.get(), "fail_internal", 13),
        kLiteRtOmniStatusOk);

    LiteRtOmniOutput* raw_out = nullptr;
    ASSERT_EQ(litert_omni_session_process_next(session.get(), &raw_out),
              kLiteRtOmniStatusOk);
    {
      OutputPtr out(raw_out, &litert_omni_output_delete);
      const float* samples = reinterpret_cast<const float*>(0x1);
      size_t n = 99;
      const uint8_t* meta_bytes = nullptr;
      size_t meta_size = 0;
      ASSERT_EQ(litert_omni_output_get_audio(out.get(), &samples, &n,
                                             &meta_bytes, &meta_size),
                kLiteRtOmniStatusOk);
      EXPECT_EQ(samples, nullptr);
      EXPECT_EQ(n, 0u);

      OmniAudioOutputMetadata meta =
          ParseAudioOutputMetadata(meta_bytes, meta_size);
      EXPECT_EQ(meta.sample_rate_hz(), 16000);
      EXPECT_EQ(meta.num_samples(), 0u);
    }

    ASSERT_EQ(litert_omni_session_process_next(session.get(), &raw_out),
              kLiteRtOmniStatusOk);
    {
      OutputPtr out(raw_out, &litert_omni_output_delete);
      const uint8_t* data = reinterpret_cast<const uint8_t*>(0x1);
      size_t n = 99;
      const uint8_t* meta_bytes = nullptr;
      size_t meta_size = 0;
      ASSERT_EQ(litert_omni_output_get_image(out.get(), &data, &n, &meta_bytes,
                                             &meta_size),
                kLiteRtOmniStatusOk);
      EXPECT_EQ(data, nullptr);
      EXPECT_EQ(n, 0u);

      OmniImageOutputMetadata meta =
          ParseImageOutputMetadata(meta_bytes, meta_size);
      EXPECT_EQ(meta.width(), 0);
      EXPECT_EQ(meta.height(), 0);
      EXPECT_EQ(meta.channels(), 3);
      EXPECT_EQ(meta.num_bytes(), 0u);
    }

    ASSERT_EQ(litert_omni_session_process_next(session.get(), &raw_out),
              kLiteRtOmniStatusOk);
    {
      OutputPtr out(raw_out, &litert_omni_output_delete);
      LiteRtOmniOutputType t = kLiteRtOmniOutputTypeText;
      ASSERT_EQ(litert_omni_output_get_type(out.get(), &t),
                kLiteRtOmniStatusOk);
      EXPECT_EQ(t, kLiteRtOmniOutputTypeEndOfOutput);
    }

    raw_out = reinterpret_cast<LiteRtOmniOutput*>(0x1);
    EXPECT_EQ(litert_omni_session_process_next(session.get(), &raw_out),
              kLiteRtOmniStatusInternal);
    EXPECT_EQ(raw_out, nullptr);
    EXPECT_THAT(litert_omni_get_last_error_message(),
                HasSubstr("Injected runtime failure"));

    ASSERT_EQ(litert_omni_session_reset(session.get()), kLiteRtOmniStatusOk);
    ASSERT_EQ(
        litert_omni_input_source_push_text(source.get(), "fail_on_flush", 13),
        kLiteRtOmniStatusOk);
    raw_out = reinterpret_cast<LiteRtOmniOutput*>(0x1);
    EXPECT_EQ(litert_omni_session_flush(session.get(), &raw_out),
              kLiteRtOmniStatusInternal);
    EXPECT_EQ(raw_out, nullptr);
  }

  // 3. Synchronous ProcessAsync startup failure (null thread pool) + session
  // create failure.
  {
    StreamCollector collector;
    OmniEngineSettings settings;
    settings.set_model_path("null_thread_pool");
    EnginePtr engine = MakeEngine("fake-error", &settings);

    InputSourcePtr source = MakeInputSource();
    SessionPtr session = MakeSession(engine.get(), source.get());
    EXPECT_EQ(litert_omni_session_process_async(
                  session.get(), &CollectStreamCallback, &collector),
              kLiteRtOmniStatusFailedPrecondition);
  }

  {
    OmniEngineSettings settings;
    settings.set_model_path("fail_session_create");
    EnginePtr engine = MakeEngine("fake-error", &settings);

    InputSourcePtr source = MakeInputSource();
    LiteRtOmniSession* raw_session = reinterpret_cast<LiteRtOmniSession*>(0x1);
    EXPECT_EQ(litert_omni_engine_create_session(engine.get(), source.get(),
                                                &raw_session),
              kLiteRtOmniStatusResourceExhausted);
    EXPECT_EQ(raw_session, nullptr);
    const float sample = 0.0f;
    const uint8_t img[4] = {1, 2, 3, 4};
    EXPECT_EQ(litert_omni_input_source_push_text(source.get(), "x", 1),
              kLiteRtOmniStatusFailedPrecondition);
    EXPECT_EQ(
        litert_omni_input_source_push_audio_metadata(source.get(), nullptr, 0),
        kLiteRtOmniStatusFailedPrecondition);
    EXPECT_EQ(litert_omni_input_source_push_audio(source.get(), &sample, 1),
              kLiteRtOmniStatusFailedPrecondition);
    EXPECT_EQ(
        litert_omni_input_source_push_image(source.get(), img, 4, nullptr, 0),
        kLiteRtOmniStatusFailedPrecondition);
    EXPECT_EQ(litert_omni_input_source_push_image_gen_metadata(source.get(),
                                                               nullptr, 0),
              kLiteRtOmniStatusFailedPrecondition);
    EXPECT_EQ(litert_omni_input_source_push_end_of_input_turn(source.get()),
              kLiteRtOmniStatusFailedPrecondition);
    EXPECT_EQ(litert_omni_input_source_push_end_of_input(source.get()),
              kLiteRtOmniStatusFailedPrecondition);
    EXPECT_EQ(litert_omni_input_source_reset(source.get()),
              kLiteRtOmniStatusFailedPrecondition);
    raw_session = reinterpret_cast<LiteRtOmniSession*>(0x1);
    EXPECT_EQ(litert_omni_engine_create_session(engine.get(), source.get(),
                                                &raw_session),
              kLiteRtOmniStatusFailedPrecondition);
    EXPECT_EQ(raw_session, nullptr);
  }
}

TEST(OmniCApiTest, NullChecksOnSessionStreamChunkAndOutputApis) {
  const LiteRtOmniOutput* out_ptr =
      reinterpret_cast<const LiteRtOmniOutput*>(1);
  bool is_final = true;
  const char* err = "sentinel";
  LiteRtOmniStatusCode status = kLiteRtOmniStatusInternal;
  EXPECT_EQ(litert_omni_stream_chunk_get_output(nullptr, &out_ptr),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(out_ptr, nullptr);
  EXPECT_EQ(litert_omni_stream_chunk_get_output(nullptr, nullptr),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_stream_chunk_is_final(nullptr, &is_final),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_TRUE(is_final);
  EXPECT_EQ(litert_omni_stream_chunk_is_final(nullptr, nullptr),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_stream_chunk_get_error(nullptr, &err),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(err, nullptr);
  EXPECT_EQ(litert_omni_stream_chunk_get_error(nullptr, nullptr),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_stream_chunk_get_status_code(nullptr, &status),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(status, kLiteRtOmniStatusInternal);
  EXPECT_EQ(litert_omni_stream_chunk_get_status_code(nullptr, nullptr),
            kLiteRtOmniStatusInvalidArgument);

  LiteRtOmniSession* session_out = reinterpret_cast<LiteRtOmniSession*>(1);
  EXPECT_EQ(litert_omni_engine_create_session(nullptr, nullptr, &session_out),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(session_out, nullptr);
  EXPECT_EQ(litert_omni_engine_create_session(nullptr, nullptr, nullptr),
            kLiteRtOmniStatusInvalidArgument);

  LiteRtOmniOutput* output_out = reinterpret_cast<LiteRtOmniOutput*>(1);
  EXPECT_EQ(litert_omni_session_process_next(nullptr, &output_out),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(output_out, nullptr);
  EXPECT_EQ(litert_omni_session_process_next(nullptr, nullptr),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_session_process_async(nullptr, nullptr, nullptr),
            kLiteRtOmniStatusInvalidArgument);
  output_out = reinterpret_cast<LiteRtOmniOutput*>(1);
  EXPECT_EQ(litert_omni_session_flush(nullptr, &output_out),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(output_out, nullptr);
  EXPECT_EQ(litert_omni_session_flush(nullptr, nullptr),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(litert_omni_session_reset(nullptr),
            kLiteRtOmniStatusInvalidArgument);
  litert_omni_session_delete(nullptr);

  LiteRtOmniOutputType type = kLiteRtOmniOutputTypeText;
  EXPECT_EQ(litert_omni_output_get_type(nullptr, &type),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(type, kLiteRtOmniOutputTypeText);
  EXPECT_EQ(litert_omni_output_get_type(nullptr, nullptr),
            kLiteRtOmniStatusInvalidArgument);

  // Create a real output so every NULL-argument branch (not just `output ==
  // nullptr`) is exercised and verified for Section 6 out-param discipline.
  EnginePtr engine = MakeEngine("fake-any2any");
  InputSourcePtr source = MakeInputSource();
  SessionPtr session = MakeSession(engine.get(), source.get());
  ASSERT_EQ(litert_omni_input_source_push_text(source.get(), "hi", 2),
            kLiteRtOmniStatusOk);
  ASSERT_EQ(litert_omni_input_source_push_end_of_input(source.get()),
            kLiteRtOmniStatusOk);
  LiteRtOmniOutput* raw_real_out = nullptr;
  ASSERT_EQ(litert_omni_session_process_next(session.get(), &raw_real_out),
            kLiteRtOmniStatusOk);
  OutputPtr real_out(raw_real_out, &litert_omni_output_delete);

  EXPECT_EQ(litert_omni_output_get_type(real_out.get(), nullptr),
            kLiteRtOmniStatusInvalidArgument);

  // litert_omni_output_get_text: NULL output, NULL confirmed, NULL unconfirmed.
  const char* confirmed = "sentinel_c";
  const char* unconfirmed = "sentinel_u";
  EXPECT_EQ(litert_omni_output_get_text(nullptr, &confirmed, &unconfirmed),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(confirmed, nullptr);
  EXPECT_EQ(unconfirmed, nullptr);
  unconfirmed = "sentinel_u";
  EXPECT_EQ(litert_omni_output_get_text(real_out.get(), nullptr, &unconfirmed),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(unconfirmed, nullptr);
  confirmed = "sentinel_c";
  EXPECT_EQ(litert_omni_output_get_text(real_out.get(), &confirmed, nullptr),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(confirmed, nullptr);
  EXPECT_EQ(litert_omni_output_get_text(nullptr, nullptr, nullptr),
            kLiteRtOmniStatusInvalidArgument);

  // litert_omni_output_get_audio: all 5 single-NULL combinations.
  const float* samples = reinterpret_cast<const float*>(1);
  const uint8_t* meta = reinterpret_cast<const uint8_t*>(1);
  size_t count = 777;
  size_t meta_size = 888;

  EXPECT_EQ(litert_omni_output_get_audio(nullptr, &samples, &count, &meta,
                                         &meta_size),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(samples, nullptr);
  EXPECT_EQ(count, 777u);
  EXPECT_EQ(meta, nullptr);
  EXPECT_EQ(meta_size, 888u);

  meta = reinterpret_cast<const uint8_t*>(1);
  EXPECT_EQ(litert_omni_output_get_audio(real_out.get(), nullptr, &count, &meta,
                                         &meta_size),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(count, 777u);
  EXPECT_EQ(meta, nullptr);
  EXPECT_EQ(meta_size, 888u);

  samples = reinterpret_cast<const float*>(1);
  meta = reinterpret_cast<const uint8_t*>(1);
  EXPECT_EQ(litert_omni_output_get_audio(real_out.get(), &samples, nullptr,
                                         &meta, &meta_size),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(samples, nullptr);
  EXPECT_EQ(meta, nullptr);
  EXPECT_EQ(meta_size, 888u);

  samples = reinterpret_cast<const float*>(1);
  EXPECT_EQ(litert_omni_output_get_audio(real_out.get(), &samples, &count,
                                         nullptr, &meta_size),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(samples, nullptr);
  EXPECT_EQ(count, 777u);
  EXPECT_EQ(meta_size, 888u);

  samples = reinterpret_cast<const float*>(1);
  meta = reinterpret_cast<const uint8_t*>(1);
  EXPECT_EQ(litert_omni_output_get_audio(real_out.get(), &samples, &count,
                                         &meta, nullptr),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(samples, nullptr);
  EXPECT_EQ(count, 777u);
  EXPECT_EQ(meta, nullptr);

  // litert_omni_output_get_image: all 5 single-NULL combinations.
  const uint8_t* bytes = reinterpret_cast<const uint8_t*>(1);
  meta = reinterpret_cast<const uint8_t*>(1);
  EXPECT_EQ(
      litert_omni_output_get_image(nullptr, &bytes, &count, &meta, &meta_size),
      kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(bytes, nullptr);
  EXPECT_EQ(count, 777u);
  EXPECT_EQ(meta, nullptr);
  EXPECT_EQ(meta_size, 888u);

  meta = reinterpret_cast<const uint8_t*>(1);
  EXPECT_EQ(litert_omni_output_get_image(real_out.get(), nullptr, &count, &meta,
                                         &meta_size),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(count, 777u);
  EXPECT_EQ(meta, nullptr);
  EXPECT_EQ(meta_size, 888u);

  bytes = reinterpret_cast<const uint8_t*>(1);
  meta = reinterpret_cast<const uint8_t*>(1);
  EXPECT_EQ(litert_omni_output_get_image(real_out.get(), &bytes, nullptr, &meta,
                                         &meta_size),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(bytes, nullptr);
  EXPECT_EQ(meta, nullptr);
  EXPECT_EQ(meta_size, 888u);

  bytes = reinterpret_cast<const uint8_t*>(1);
  EXPECT_EQ(litert_omni_output_get_image(real_out.get(), &bytes, &count,
                                         nullptr, &meta_size),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(bytes, nullptr);
  EXPECT_EQ(count, 777u);
  EXPECT_EQ(meta_size, 888u);

  bytes = reinterpret_cast<const uint8_t*>(1);
  meta = reinterpret_cast<const uint8_t*>(1);
  EXPECT_EQ(litert_omni_output_get_image(real_out.get(), &bytes, &count, &meta,
                                         nullptr),
            kLiteRtOmniStatusInvalidArgument);
  EXPECT_EQ(bytes, nullptr);
  EXPECT_EQ(count, 777u);
  EXPECT_EQ(meta, nullptr);

  litert_omni_output_delete(nullptr);
}

TEST(OmniCApiTest, FakePipelinesResetFlushAndWrongInputType) {
  {
    EnginePtr engine = MakeEngine("fake-asr");
    InputSourcePtr source = MakeInputSource();
    SessionPtr session = MakeSession(engine.get(), source.get());

    ASSERT_EQ(litert_omni_input_source_push_text(source.get(), "bad", 3),
              kLiteRtOmniStatusOk);
    LiteRtOmniOutput* raw_out = nullptr;
    EXPECT_EQ(litert_omni_session_process_next(session.get(), &raw_out),
              kLiteRtOmniStatusInvalidArgument);
    EXPECT_EQ(raw_out, nullptr);

    ASSERT_EQ(litert_omni_session_reset(session.get()), kLiteRtOmniStatusOk);
    OmniAudioInputMetadata meta;
    meta.set_sample_rate_hz(8000);
    meta.set_num_channels(1);
    ASSERT_EQ(PushAudioMetadata(source.get(), meta), kLiteRtOmniStatusOk);
    const float samples[] = {0.1f, 0.2f};
    ASSERT_EQ(litert_omni_input_source_push_audio(source.get(), samples, 2),
              kLiteRtOmniStatusOk);
    ASSERT_EQ(litert_omni_input_source_push_end_of_input(source.get()),
              kLiteRtOmniStatusOk);
    ASSERT_EQ(litert_omni_session_flush(session.get(), &raw_out),
              kLiteRtOmniStatusOk);
    OutputPtr out(raw_out, &litert_omni_output_delete);
    const char* confirmed = nullptr;
    const char* unconfirmed = nullptr;
    ASSERT_EQ(litert_omni_output_get_text(out.get(), &confirmed, &unconfirmed),
              kLiteRtOmniStatusOk);
    EXPECT_STREQ(confirmed, "asr:2@8000Hz/1ch");
  }

  {
    EnginePtr engine = MakeEngine("fake-tts");
    InputSourcePtr source = MakeInputSource();
    SessionPtr session = MakeSession(engine.get(), source.get());

    const float samples[] = {0.1f};
    ASSERT_EQ(litert_omni_input_source_push_audio(source.get(), samples, 1),
              kLiteRtOmniStatusOk);
    LiteRtOmniOutput* raw_out = nullptr;
    EXPECT_EQ(litert_omni_session_process_next(session.get(), &raw_out),
              kLiteRtOmniStatusInvalidArgument);
    ASSERT_EQ(litert_omni_session_reset(session.get()), kLiteRtOmniStatusOk);
  }

  {
    EnginePtr engine = MakeEngine("fake-t2i");
    InputSourcePtr source = MakeInputSource();
    SessionPtr session = MakeSession(engine.get(), source.get());

    const float samples[] = {0.1f};
    ASSERT_EQ(litert_omni_input_source_push_audio(source.get(), samples, 1),
              kLiteRtOmniStatusOk);
    LiteRtOmniOutput* raw_out = nullptr;
    EXPECT_EQ(litert_omni_session_process_next(session.get(), &raw_out),
              kLiteRtOmniStatusInvalidArgument);
    ASSERT_EQ(litert_omni_session_reset(session.get()), kLiteRtOmniStatusOk);
  }

  {
    EnginePtr engine = MakeEngine("fake-error");
    InputSourcePtr source = MakeInputSource();
    SessionPtr session = MakeSession(engine.get(), source.get());

    const float samples[] = {0.1f};
    ASSERT_EQ(litert_omni_input_source_push_audio(source.get(), samples, 1),
              kLiteRtOmniStatusOk);
    LiteRtOmniOutput* raw_out = nullptr;
    EXPECT_EQ(litert_omni_session_process_next(session.get(), &raw_out),
              kLiteRtOmniStatusInvalidArgument);
    ASSERT_EQ(litert_omni_session_reset(session.get()), kLiteRtOmniStatusOk);

    ASSERT_EQ(litert_omni_input_source_push_text(source.get(),
                                                 "fail_unavailable", 16),
              kLiteRtOmniStatusOk);
    EXPECT_EQ(litert_omni_session_process_next(session.get(), &raw_out),
              kLiteRtOmniStatusUnavailable);
  }
}

}  // namespace
