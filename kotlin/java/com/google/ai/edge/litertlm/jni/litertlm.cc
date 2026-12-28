// Copyright 2025 Google LLC.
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

#include <jni.h>
#include <sys/stat.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/container/flat_hash_set.h"  // from @com_google_absl
#include "absl/functional/any_invocable.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "nlohmann/json_fwd.hpp"  // from @nlohmann_json
#include "litert/cc/internal/scoped_file.h"  // from @litert
#include "c/engine.h"
#include "c/model_info.h"
#include "c/model_sync.h"
#include "kotlin/java/com/google/ai/edge/litertlm/jni/jni_utils.h"
#include "runtime/components/constrained_decoding/llg_constraint_config.h"
#include "runtime/components/constrained_decoding/no_repeat_ngram_config.h"
#include "runtime/components/constrained_decoding/repetition_penalty_config.h"
#include "runtime/components/constrained_decoding/suppress_tokens_config.h"
#include "runtime/components/constrained_decoding/tool_choice.h"
#include "runtime/components/model_resources.h"
#include "runtime/components/model_resources_litert_lm.h"
#include "runtime/components/prompt_template.h"
#include "runtime/conversation/conversation.h"
#include "runtime/conversation/end_of_turn.h"
#include "runtime/conversation/io_types.h"
#include "runtime/conversation/model_data_processor/config_registry.h"
#include "runtime/conversation/model_data_processor/gemma4_data_processor_config.h"
#include "runtime/conversation/thinking_config.h"
#include "runtime/core/embedding_engine_impl.h"
#include "runtime/engine/embedding_engine.h"
#include "runtime/engine/embedding_engine_settings.h"
#include "runtime/engine/engine.h"
#include "runtime/engine/engine_factory.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/io_types.h"
#include "runtime/executor/executor_settings_base.h"
#include "runtime/executor/llm_executor_settings.h"
#include "runtime/executor/speculative_decoding_mode.h"
#include "runtime/proto/sampler_params.pb.h"
#include "runtime/util/file_util.h"
#include "runtime/util/litert_lm_loader.h"
#include "runtime/util/litert_util.h"
#include "runtime/util/logging.h"

// For Windows, __declspec( dllexport ) is required to export function in .dll.
// https://learn.microsoft.com/en-us/cpp/cpp/using-dllimport-and-dllexport-in-cpp-classes?view=msvc-170
//
// _WIN32 is defined as 1 when the compilation target is 32-bit ARM, 64-bit ARM,
// x86, x64, or ARM64EC. Otherwise, undefined.
// https://learn.microsoft.com/en-us/cpp/preprocessor/predefined-macros
#if defined(_WIN32)
#define LITERTLM_JNIEXPORT __declspec(dllexport)
#else
#define LITERTLM_JNIEXPORT JNIEXPORT
#endif  // _WIN32

#define JNI_METHOD(METHOD_NAME) \
  Java_com_google_ai_edge_litertlm_LiteRtLmJni_##METHOD_NAME

namespace {
using litert::lm::Backend;
using litert::lm::Channel;
using litert::lm::Conversation;
using litert::lm::ConversationConfig;
using litert::lm::Engine;
using litert::lm::EngineFactory;
using litert::lm::EngineSettings;
using litert::lm::FileExists;
using litert::lm::InputAudio;
using litert::lm::InputData;
using litert::lm::InputImage;
using litert::lm::InputText;
using litert::lm::JsonPreface;
using litert::lm::Message;
using litert::lm::ModelAssets;
using litert::lm::Preface;
using litert::lm::PromptTemplate;
using litert::lm::Responses;
using litert::lm::SessionConfig;
using litert::lm::proto::SamplerParameters;

using litert::lm::jni::ClassAndMethod;
using litert::lm::jni::GetClassAndMethod;
using litert::lm::jni::GetJniEnvAndAttach;
using litert::lm::jni::JStringToStandardUtf8;
using litert::lm::jni::JStringToString;
using litert::lm::jni::NewStringStandardUTF;
using litert::lm::jni::ScopedGlobalRef;
using litert::lm::jni::ScopedLocalRef;
using litert::lm::jni::ToJavaFloatArray;

// Throws a Kotlin `LiteRtLmCancellationException`, a `CancellationException`
// with the status code `CANCELLED`, with `message`.
void ThrowLiteRtLmCancellationException(JNIEnv* env,
                                        const std::string& message) {
  // On failure, each JNI call below leaves a pending exception, e.g. an
  // OutOfMemoryError, which is thrown instead.
  ScopedLocalRef<jclass> exception_class(
      env, env->FindClass(
               "com/google/ai/edge/litertlm/LiteRtLmCancellationException"));
  if (exception_class.get() == nullptr) {
    return;
  }
  jmethodID constructor = env->GetMethodID(exception_class.get(), "<init>",
                                           "(Ljava/lang/String;)V");
  if (constructor == nullptr) {
    return;
  }
  ScopedLocalRef<jstring> j_message(env, NewStringStandardUTF(env, message));
  if (j_message.get() == nullptr) {
    return;
  }
  ScopedLocalRef<jthrowable> exception(
      env, static_cast<jthrowable>(env->NewObject(
               exception_class.get(), constructor, j_message.get())));
  if (exception.get() != nullptr) {
    env->Throw(exception.get());
  }
}

// Throws a Kotlin `LiteRtLmJniException` with `message` and the status code
// `code`, which the exception exposes as its `statusCode`. A call interrupted
// by CancelProcess() (`kCancelled`) throws a `LiteRtLmCancellationException`
// instead, so that callers can keep detecting it as a `CancellationException`.
void ThrowLiteRtLmJniException(JNIEnv* env, absl::StatusCode code,
                               const std::string& message) {
  if (code == absl::StatusCode::kCancelled) {
    ThrowLiteRtLmCancellationException(env, message);
    return;
  }
  // On failure, each JNI call below leaves a pending exception, e.g. an
  // OutOfMemoryError, which is thrown instead.
  ScopedLocalRef<jclass> exception_class(
      env, env->FindClass("com/google/ai/edge/litertlm/LiteRtLmJniException"));
  if (exception_class.get() == nullptr) return;
  jmethodID constructor = env->GetMethodID(exception_class.get(), "<init>",
                                           "(Ljava/lang/String;I)V");
  if (constructor == nullptr) return;
  ScopedLocalRef<jstring> j_message(env, NewStringStandardUTF(env, message));
  if (j_message.get() == nullptr) return;
  ScopedLocalRef<jthrowable> exception(
      env, static_cast<jthrowable>(env->NewObject(exception_class.get(),
                                                  constructor, j_message.get(),
                                                  static_cast<jint>(code))));
  if (exception.get() != nullptr) {
    env->Throw(exception.get());
  }
}

// Throws a Kotlin `LiteRtLmJniException` with `message` and the code of the
// failed `status`.
void ThrowLiteRtLmJniException(JNIEnv* env, const absl::Status& status,
                               const std::string& message) {
  ThrowLiteRtLmJniException(env, status.code(), message);
}

absl::StatusOr<litert::lm::ActivationDataType> ConvertActivationDataType(
    jint activation_data_type) {
  switch (activation_data_type) {
    case 0:
      return litert::lm::ActivationDataType::FLOAT32;
    case 1:
      return litert::lm::ActivationDataType::FLOAT16;
    case 2:
      return litert::lm::ActivationDataType::INT16;
    case 3:
      return litert::lm::ActivationDataType::INT8;
    default:
      return absl::InvalidArgumentError(absl::StrCat(
          "Unsupported activation data type: ", activation_data_type));
  }
}

// Helper function to convert BenchmarkInfo to Java object
jobject CreateBenchmarkInfoJni(
    JNIEnv* env, const litert::lm::BenchmarkInfo& benchmark_info) {
  int last_prefill_token_count = 0;
  if (benchmark_info.GetTotalPrefillTurns() > 0) {
    auto turn = benchmark_info.GetPrefillTurn(
        benchmark_info.GetTotalPrefillTurns() - 1);
    if (turn.ok()) {
      last_prefill_token_count = turn->num_tokens;
    }
  }

  int last_decode_token_count = 0;
  if (benchmark_info.GetTotalDecodeTurns() > 0) {
    auto turn =
        benchmark_info.GetDecodeTurn(benchmark_info.GetTotalDecodeTurns() - 1);
    if (turn.ok()) {
      last_decode_token_count = turn->num_tokens;
    }
  }

  double last_prefill_tokens_per_second = benchmark_info.GetPrefillTokensPerSec(
      benchmark_info.GetTotalPrefillTurns() - 1);

  double last_decode_tokens_per_second = benchmark_info.GetDecodeTokensPerSec(
      benchmark_info.GetTotalDecodeTurns() - 1);

  ScopedLocalRef<jclass> hash_map_cls(env, env->FindClass("java/util/HashMap"));
  jmethodID hash_map_ctor =
      env->GetMethodID(hash_map_cls.get(), "<init>", "()V");
  jmethodID hash_map_put = env->GetMethodID(
      hash_map_cls.get(), "put",
      "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
  ScopedLocalRef<jobject> mark_durations_map(
      env, env->NewObject(hash_map_cls.get(), hash_map_ctor));

  ScopedLocalRef<jclass> double_cls(env, env->FindClass("java/lang/Double"));
  jmethodID double_ctor = env->GetMethodID(double_cls.get(), "<init>", "(D)V");
  for (const auto& [mark_name, duration] : benchmark_info.GetMarkDurations()) {
    ScopedLocalRef<jstring> key(env, NewStringStandardUTF(env, mark_name));
    ScopedLocalRef<jobject> val(
        env, env->NewObject(double_cls.get(), double_ctor,
                            absl::ToDoubleSeconds(duration)));
    ScopedLocalRef<jobject> prev(
        env, env->CallObjectMethod(mark_durations_map.get(), hash_map_put,
                                   key.get(), val.get()));
  }

  ScopedLocalRef<jclass> benchmark_info_cls(
      env, env->FindClass("com/google/ai/edge/litertlm/BenchmarkInfo"));
  jmethodID benchmark_info_ctor = env->GetMethodID(
      benchmark_info_cls.get(), "<init>", "(DDIIDDLjava/util/Map;ID)V");

  for (const auto& phase : benchmark_info.GetInitPhases()) {
    ABSL_VLOG(1) << "Init phase: " << phase.first << " took "
                 << absl::ToDoubleMilliseconds(phase.second) << " ms";
  }

  return env->NewObject(
      benchmark_info_cls.get(), benchmark_info_ctor,
      absl::ToDoubleSeconds(benchmark_info.GetTotalInitTime()),
      benchmark_info.GetTimeToFirstToken(), last_prefill_token_count,
      last_decode_token_count, last_prefill_tokens_per_second,
      last_decode_tokens_per_second, mark_durations_map.get(),
      static_cast<jint>(benchmark_info.GetMaxNumTokens()),
      absl::ToDoubleSeconds(benchmark_info.GetInitToFirstTokenTime()));
}

// Returns the native callback of a session stream, which forwards the responses
// to `callback`, a Kotlin `LiteRtLmJni.JniInferenceCallback`. The returned
// callback holds a global reference to `callback`, which it deletes after the
// final response, i.e. after calling `onDone` or `onError`, or when it is
// destroyed without being called, e.g. if the stream fails to start.
absl::AnyInvocable<void(absl::StatusOr<Responses>)> CreateSessionStreamCallback(
    JNIEnv* env, JavaVM* jvm, jobject callback) {
  jclass callback_class = env->GetObjectClass(callback);
  jmethodID on_response_mid =
      env->GetMethodID(callback_class, "onNext", "(Ljava/lang/String;)V");
  jmethodID on_done_mid = env->GetMethodID(callback_class, "onDone", "()V");
  jmethodID on_error_mid =
      env->GetMethodID(callback_class, "onError", "(ILjava/lang/String;)V");
  env->DeleteLocalRef(callback_class);

  ScopedGlobalRef<jobject> callback_ref(env, callback);

  return [jvm, callback_ref = std::move(callback_ref), on_response_mid,
          on_done_mid, on_error_mid](
             absl::StatusOr<Responses> responses) mutable {
    jobject callback_global = callback_ref.get();
    if (callback_global == nullptr) return;
    bool attached = false;
    JNIEnv* env = GetJniEnvAndAttach(jvm, &attached);
    if (!env) return;

    if (responses.ok()) {
      if (responses->GetTaskState() == litert::lm::TaskState::kDone) {
        env->CallVoidMethod(callback_global, on_done_mid);
        // Deletes the global reference; the thread is detached below.
        callback_ref.reset();
      } else if (responses->GetTaskState() ==
                 litert::lm::TaskState::kMaxNumTokensReached) {
        // A full KV cache (context window) is RESOURCE_EXHAUSTED, like the C
        // API's stream chunk for kMaxNumTokensReached (c/engine.cc) and the
        // Conversation's ContextLimitReachedError. RESOURCE_EXHAUSTED is also
        // used for out-of-memory errors, so the message tells the
        // context-limit case apart.
        jstring message =
            NewStringStandardUTF(env, "Maximum kv-cache size reached.");
        env->CallVoidMethod(
            callback_global, on_error_mid,
            static_cast<jint>(absl::StatusCode::kResourceExhausted), message);
        env->DeleteLocalRef(message);
        callback_ref.reset();
      } else if (responses->GetTaskState() ==
                     litert::lm::TaskState::kCancelled ||
                 responses->GetTaskState() ==
                     litert::lm::TaskState::kDependentTaskCancelled) {
        // kDependentTaskCancelled too: a decode stream that starts with an
        // internal prefill task (prompt template applied in the session) ends
        // that way when the prefill is cancelled, and must also end here.
        jstring message = NewStringStandardUTF(env, "Process cancelled.");
        env->CallVoidMethod(callback_global, on_error_mid,
                            static_cast<jint>(absl::StatusCode::kCancelled),
                            message);
        env->DeleteLocalRef(message);
        callback_ref.reset();
      } else if (!responses->GetTexts().empty()) {
        jstring response_jstr =
            NewStringStandardUTF(env, responses->GetTexts()[0]);
        env->CallVoidMethod(callback_global, on_response_mid, response_jstr);
        env->DeleteLocalRef(response_jstr);
      }
    } else {
      ABSL_LOG(WARNING) << "Receive callback OnError: " << responses.status();
      jstring message =
          NewStringStandardUTF(env, std::string(responses.status().message()));
      env->CallVoidMethod(callback_global, on_error_mid,
                          (jint)responses.status().code(), message);
      env->DeleteLocalRef(message);
      callback_ref.reset();
    }

    if (attached && jvm->DetachCurrentThread() != JNI_OK) {
      ABSL_LOG(ERROR) << "Failed to detach from JVM in callback_fn.";
    }
  };
}

// Converts a Java InputData array to a C++ vector of InputData.
std::vector<InputData> GetNativeInputData(JNIEnv* env,
                                          jobjectArray input_data) {
  jclass text_class =
      env->FindClass("com/google/ai/edge/litertlm/InputData$Text");
  jclass audio_class =
      env->FindClass("com/google/ai/edge/litertlm/InputData$Audio");
  jclass image_class =
      env->FindClass("com/google/ai/edge/litertlm/InputData$Image");

  jmethodID text_get_text_mid =
      env->GetMethodID(text_class, "getText", "()Ljava/lang/String;");
  jmethodID audio_get_bytes_mid =
      env->GetMethodID(audio_class, "getBytes", "()[B");
  jmethodID image_get_bytes_mid =
      env->GetMethodID(image_class, "getBytes", "()[B");

  jsize num_inputs = env->GetArrayLength(input_data);
  std::vector<InputData> contents;
  contents.reserve(num_inputs);
  for (jsize i = 0; i < num_inputs; ++i) {
    jobject input_obj = env->GetObjectArrayElement(input_data, i);
    if (env->IsInstanceOf(input_obj, text_class)) {
      jstring text_jstr =
          (jstring)env->CallObjectMethod(input_obj, text_get_text_mid);
      const char* text_chars = env->GetStringUTFChars(text_jstr, nullptr);
      contents.emplace_back(InputText(text_chars));
      env->ReleaseStringUTFChars(text_jstr, text_chars);
      env->DeleteLocalRef(text_jstr);
    } else if (env->IsInstanceOf(input_obj, audio_class)) {
      jbyteArray bytes_jarr =
          (jbyteArray)env->CallObjectMethod(input_obj, audio_get_bytes_mid);
      jsize len = env->GetArrayLength(bytes_jarr);
      jbyte* bytes = env->GetByteArrayElements(bytes_jarr, nullptr);
      contents.emplace_back(
          InputAudio(std::string(reinterpret_cast<char*>(bytes), len)));
      env->ReleaseByteArrayElements(bytes_jarr, bytes, JNI_ABORT);
      env->DeleteLocalRef(bytes_jarr);
    } else if (env->IsInstanceOf(input_obj, image_class)) {
      jbyteArray bytes_jarr =
          (jbyteArray)env->CallObjectMethod(input_obj, image_get_bytes_mid);
      jsize len = env->GetArrayLength(bytes_jarr);
      jbyte* bytes = env->GetByteArrayElements(bytes_jarr, nullptr);
      contents.emplace_back(
          InputImage(std::string(reinterpret_cast<char*>(bytes), len)));
      env->ReleaseByteArrayElements(bytes_jarr, bytes, JNI_ABORT);
      env->DeleteLocalRef(bytes_jarr);
    } else {
      ThrowLiteRtLmJniException(env, absl::StatusCode::kInvalidArgument,
                                "Unsupported InputData type");
    }
    env->DeleteLocalRef(input_obj);
  }

  env->DeleteLocalRef(text_class);
  env->DeleteLocalRef(audio_class);
  env->DeleteLocalRef(image_class);

  return contents;
}

// Helper function to create SamplerParameters from Java SamplerConfig object.
//
// Only the fields that are set (not null) in the SamplerConfig are set, and the
// sampler type is left unspecified, so that the runtime keeps the model's
// default sampler values for the others (see
// SessionConfig::MaybeUpdateAndValidate).
SamplerParameters CreateSamplerParamsFromJni(JNIEnv* env,
                                             jobject sampler_config_obj) {
  SamplerParameters sampler_params;
  if (sampler_config_obj == nullptr) {
    return sampler_params;
  }

  ScopedLocalRef<jclass> sampler_config_cls(
      env, env->GetObjectClass(sampler_config_obj));
  if (sampler_config_cls.get() == nullptr) {
    return sampler_params;
  }
  ClassAndMethod integer_int_value =
      GetClassAndMethod(env, "java/lang/Integer", "intValue", "()I");
  if (integer_int_value.method_id == nullptr) {
    return sampler_params;
  }
  ClassAndMethod double_double_value =
      GetClassAndMethod(env, "java/lang/Double", "doubleValue", "()D");
  if (double_double_value.method_id == nullptr) {
    return sampler_params;
  }

  // Calls `getter` on `sampler_config_obj`, storing the boxed result in `out`
  // (nullptr if unset). Returns false on lookup failure or pending exception.
  const auto get_boxed = [&](const char* getter, const char* signature,
                             ScopedLocalRef<jobject>* out) -> bool {
    jmethodID mid =
        env->GetMethodID(sampler_config_cls.get(), getter, signature);
    if (mid == nullptr) {
      return false;
    }
    out->reset(env->CallObjectMethod(sampler_config_obj, mid));
    return !env->ExceptionCheck();
  };

  ScopedLocalRef<jobject> top_k(env, nullptr);
  if (!get_boxed("getTopK", "()Ljava/lang/Integer;", &top_k)) {
    return sampler_params;
  }
  if (top_k.get() != nullptr) {
    jint value = env->CallIntMethod(top_k.get(), integer_int_value.method_id);
    if (env->ExceptionCheck()) {
      return sampler_params;
    }
    sampler_params.set_k(value);
  }

  ScopedLocalRef<jobject> top_p(env, nullptr);
  if (!get_boxed("getTopP", "()Ljava/lang/Double;", &top_p)) {
    return sampler_params;
  }
  if (top_p.get() != nullptr) {
    jdouble value =
        env->CallDoubleMethod(top_p.get(), double_double_value.method_id);
    if (env->ExceptionCheck()) {
      return sampler_params;
    }
    sampler_params.set_p(value);
  }

  ScopedLocalRef<jobject> temperature(env, nullptr);
  if (!get_boxed("getTemperature", "()Ljava/lang/Double;", &temperature)) {
    return sampler_params;
  }
  if (temperature.get() != nullptr) {
    jdouble value =
        env->CallDoubleMethod(temperature.get(), double_double_value.method_id);
    if (env->ExceptionCheck()) {
      return sampler_params;
    }
    sampler_params.set_temperature(value);
  }

  ScopedLocalRef<jobject> seed(env, nullptr);
  if (!get_boxed("getSeed", "()Ljava/lang/Integer;", &seed)) {
    return sampler_params;
  }
  if (seed.get() != nullptr) {
    jint value = env->CallIntMethod(seed.get(), integer_int_value.method_id);
    if (env->ExceptionCheck()) {
      return sampler_params;
    }
    sampler_params.set_seed(value);
  }

  return sampler_params;
}

litert::lm::ThinkingConfig CreateThinkingConfigFromJni(
    JNIEnv* env, jobject thinking_config_obj) {
  jclass thinking_config_cls = env->GetObjectClass(thinking_config_obj);

  jmethodID get_enable_thinking_mid =
      env->GetMethodID(thinking_config_cls, "getEnableThinking", "()Z");
  bool enable_thinking =
      env->CallBooleanMethod(thinking_config_obj, get_enable_thinking_mid);

  jmethodID get_thinking_token_budget_mid =
      env->GetMethodID(thinking_config_cls, "getThinkingTokenBudget", "()I");
  int thinking_token_budget =
      env->CallIntMethod(thinking_config_obj, get_thinking_token_budget_mid);

  env->DeleteLocalRef(thinking_config_cls);

  return litert::lm::ThinkingConfig(enable_thinking, thinking_token_budget);
}

std::optional<float> GetOptionalFloatFieldFromJni(JNIEnv* env, jobject obj,
                                                  jclass cls,
                                                  const char* method_name) {
  jmethodID mid = env->GetMethodID(cls, method_name, "()Ljava/lang/Float;");
  if (mid == nullptr) {
    if (env->ExceptionCheck()) env->ExceptionClear();
    return std::nullopt;
  }
  jobject float_obj = env->CallObjectMethod(obj, mid);
  if (float_obj == nullptr) {
    return std::nullopt;
  }
  jclass float_cls = env->FindClass("java/lang/Float");
  jmethodID float_val_mid = env->GetMethodID(float_cls, "floatValue", "()F");
  float val = env->CallFloatMethod(float_obj, float_val_mid);
  env->DeleteLocalRef(float_cls);
  env->DeleteLocalRef(float_obj);
  return val;
}

std::optional<int> GetOptionalIntFieldFromJni(JNIEnv* env, jobject obj,
                                              jclass cls,
                                              const char* method_name) {
  jmethodID mid = env->GetMethodID(cls, method_name, "()Ljava/lang/Integer;");
  if (mid == nullptr) {
    if (env->ExceptionCheck()) env->ExceptionClear();
    return std::nullopt;
  }
  jobject int_obj = env->CallObjectMethod(obj, mid);
  if (int_obj == nullptr) {
    return std::nullopt;
  }
  jclass int_cls = env->FindClass("java/lang/Integer");
  jmethodID int_val_mid = env->GetMethodID(int_cls, "intValue", "()I");
  int val = env->CallIntMethod(int_obj, int_val_mid);
  env->DeleteLocalRef(int_cls);
  env->DeleteLocalRef(int_obj);
  return val;
}

litert::lm::RepetitionPenaltyConfig CreateRepetitionPenaltyConfigFromJni(
    JNIEnv* env, jobject repetition_penalty_config_obj) {
  jclass cls = env->GetObjectClass(repetition_penalty_config_obj);

  auto repetition_penalty_opt = GetOptionalFloatFieldFromJni(
      env, repetition_penalty_config_obj, cls, "getRepetitionPenalty");
  auto presence_penalty_opt = GetOptionalFloatFieldFromJni(
      env, repetition_penalty_config_obj, cls, "getPresencePenalty");
  auto frequency_penalty_opt = GetOptionalFloatFieldFromJni(
      env, repetition_penalty_config_obj, cls, "getFrequencyPenalty");
  auto window_size_opt = GetOptionalIntFieldFromJni(
      env, repetition_penalty_config_obj, cls, "getWindowSize");

  env->DeleteLocalRef(cls);

  auto default_config = litert::lm::RepetitionPenaltyConfig::Default();
  return litert::lm::RepetitionPenaltyConfig(
      repetition_penalty_opt.has_value() ? *repetition_penalty_opt
                                         : default_config.repetition_penalty(),
      presence_penalty_opt.has_value() ? *presence_penalty_opt
                                       : default_config.presence_penalty(),
      frequency_penalty_opt.has_value() ? *frequency_penalty_opt
                                        : default_config.frequency_penalty(),
      window_size_opt.has_value() ? *window_size_opt
                                  : default_config.window_size());
}

litert::lm::NoRepeatNgramConfig CreateNoRepeatNgramConfigFromJni(
    JNIEnv* env, jobject no_repeat_ngram_config_obj) {
  jclass cls = env->GetObjectClass(no_repeat_ngram_config_obj);

  auto no_repeat_ngram_size_opt = GetOptionalIntFieldFromJni(
      env, no_repeat_ngram_config_obj, cls, "getNoRepeatNgramSize");
  auto window_size_opt = GetOptionalIntFieldFromJni(
      env, no_repeat_ngram_config_obj, cls, "getWindowSize");

  env->DeleteLocalRef(cls);

  auto default_config = litert::lm::NoRepeatNgramConfig::Default();
  return litert::lm::NoRepeatNgramConfig(
      no_repeat_ngram_size_opt.has_value()
          ? *no_repeat_ngram_size_opt
          : default_config.no_repeat_ngram_size(),
      window_size_opt.has_value() ? *window_size_opt
                                  : default_config.window_size());
}

litert::lm::SuppressTokensConfig CreateSuppressTokensConfigFromJni(
    JNIEnv* env, jintArray suppress_tokens_array) {
  absl::flat_hash_set<int> suppress_tokens;
  if (suppress_tokens_array != nullptr) {
    jsize size = env->GetArrayLength(suppress_tokens_array);
    jint* elements = env->GetIntArrayElements(suppress_tokens_array, nullptr);
    for (int i = 0; i < size; ++i) {
      suppress_tokens.insert(elements[i]);
    }
    env->ReleaseIntArrayElements(suppress_tokens_array, elements, JNI_ABORT);
  }
  return litert::lm::SuppressTokensConfig(std::move(suppress_tokens));
}

// Converts the tool choice from `toNativeType` and `toNativeNames` in
// ToolChoice.kt. Returns nullopt for type 0 (no tool choice).
absl::StatusOr<std::optional<litert::lm::ToolChoice>> CreateToolChoiceFromJni(
    JNIEnv* env, jint tool_choice_type, jobjectArray tool_choice_names) {
  using ::litert::lm::ToolChoice;
  std::vector<std::string> names;
  if (tool_choice_names != nullptr) {
    const jsize num_names = env->GetArrayLength(tool_choice_names);
    names.reserve(num_names);
    for (jsize i = 0; i < num_names; ++i) {
      ScopedLocalRef<jstring> name(
          env, static_cast<jstring>(
                   env->GetObjectArrayElement(tool_choice_names, i)));
      names.push_back(JStringToString(env, name.get()));
    }
  }
  switch (tool_choice_type) {
    case 0:
      return std::nullopt;
    case 1:
      return ToolChoice{.choice = ToolChoice::Auto{}};
    case 2:
      return ToolChoice{.choice = ToolChoice::None{}};
    case 3:
      return ToolChoice{.choice = ToolChoice::Required{}};
    case 4:
      if (names.size() != 1) {
        return absl::InvalidArgumentError(
            absl::StrCat("A forced function tool choice needs one name, got ",
                         names.size(), "."));
      }
      return ToolChoice{
          .choice = ToolChoice::ForcedFunction{.name = std::move(names[0])}};
    case 5:  // AllowedTools with required = false.
    case 6:  // AllowedTools with required = true.
      return ToolChoice{
          .choice = ToolChoice::AllowedTools{
              .names = std::move(names), .required = tool_choice_type == 6}};
    default:
      return absl::InvalidArgumentError(
          absl::StrCat("Unsupported tool choice type: ", tool_choice_type));
  }
}

nlohmann::ordered_json GetExtraContextJson(JNIEnv* env,
                                           jstring extra_context_json_string) {
  const char* extra_context_chars =
      env->GetStringUTFChars(extra_context_json_string, nullptr);
  nlohmann::ordered_json extra_context_json;
  if (extra_context_chars != nullptr) {
    extra_context_json = nlohmann::ordered_json::parse(extra_context_chars);
  }
  env->ReleaseStringUTFChars(extra_context_json_string, extra_context_chars);
  return extra_context_json;
}

std::optional<int> GetOptionalInt(JNIEnv* env, jobject integer_obj) {
  if (integer_obj == nullptr) return std::nullopt;
  jclass integer_class = env->FindClass("java/lang/Integer");
  jmethodID int_value_mid = env->GetMethodID(integer_class, "intValue", "()I");
  jint value = env->CallIntMethod(integer_obj, int_value_mid);
  env->DeleteLocalRef(integer_class);
  return value;
}

std::optional<float> GetOptionalFloat(JNIEnv* env, jobject float_obj) {
  if (float_obj == nullptr) return std::nullopt;
  jclass float_class = env->FindClass("java/lang/Float");
  jmethodID float_value_mid =
      env->GetMethodID(float_class, "floatValue", "()F");
  jfloat value = env->CallFloatMethod(float_obj, float_value_mid);
  env->DeleteLocalRef(float_class);
  return value;
}

std::optional<double> GetOptionalDouble(JNIEnv* env, jobject double_obj) {
  if (double_obj == nullptr) return std::nullopt;
  ScopedLocalRef<jclass> double_class(env, env->FindClass("java/lang/Double"));
  if (double_class.get() == nullptr) return std::nullopt;
  jmethodID double_value_mid =
      env->GetMethodID(double_class.get(), "doubleValue", "()D");
  if (double_value_mid == nullptr) return std::nullopt;
  jdouble value = env->CallDoubleMethod(double_obj, double_value_mid);
  if (env->ExceptionCheck()) return std::nullopt;
  return value;
}

std::optional<bool> GetOptionalBoolean(JNIEnv* env, jobject boolean_obj) {
  if (boolean_obj == nullptr) return std::nullopt;
  jclass boolean_class = env->FindClass("java/lang/Boolean");
  jmethodID boolean_value_mid =
      env->GetMethodID(boolean_class, "booleanValue", "()Z");
  jboolean value = env->CallBooleanMethod(boolean_obj, boolean_value_mid);
  env->DeleteLocalRef(boolean_class);
  return (value == JNI_TRUE);
}

// Values of the Kotlin `SpeculativeDecodingMode.value`, which match the C API's
// `LiteRtLmSpeculativeDecodingMode`.
constexpr int kSpeculativeDecodingModeOff = 0;
constexpr int kSpeculativeDecodingModeOn = 1;
constexpr int kSpeculativeDecodingModeAdaptive = 2;

// Converts the optional speculative decoding mode (boxed Integer holding a
// Kotlin `SpeculativeDecodingMode.value`) to the runtime's mode. Returns false
// and throws a Java exception if the value is out of range.
bool GetOptionalSpeculativeDecodingMode(
    JNIEnv* env, jobject mode_obj,
    std::optional<litert::lm::SpeculativeDecodingMode>& runtime_mode) {
  runtime_mode = std::nullopt;
  std::optional<int> mode = GetOptionalInt(env, mode_obj);
  if (!mode.has_value()) return true;
  switch (*mode) {
    case kSpeculativeDecodingModeOff:
      runtime_mode = litert::lm::SpeculativeDecodingMode::kOff;
      return true;
    case kSpeculativeDecodingModeOn:
      runtime_mode = litert::lm::SpeculativeDecodingMode::kOn;
      return true;
    case kSpeculativeDecodingModeAdaptive:
      runtime_mode = litert::lm::SpeculativeDecodingMode::kAdaptive;
      return true;
    default:
      ThrowLiteRtLmJniException(
          env, absl::StatusCode::kInvalidArgument,
          absl::StrCat("Invalid speculative decoding mode: ", *mode));
      return false;
  }
}

// Sets the speculative decoding mode of `config` (an `EngineSettings` or a
// `SessionConfig`) from the optional `mode_obj` (boxed Integer holding a Kotlin
// `SpeculativeDecodingMode.value`) or, when that is null, from the deprecated
// optional `enable_speculative_decoding_obj` (boxed Boolean; true is on).
// Leaves `config` unchanged when both are null. Returns false and throws a Java
// exception if the mode is out of range.
template <typename ConfigT>
bool ApplyOptionalSpeculativeDecodingMode(
    JNIEnv* env, jobject mode_obj, jobject enable_speculative_decoding_obj,
    ConfigT& config) {
  std::optional<litert::lm::SpeculativeDecodingMode> runtime_mode;
  if (!GetOptionalSpeculativeDecodingMode(env, mode_obj, runtime_mode)) {
    return false;
  }
  if (!runtime_mode.has_value()) {
    std::optional<bool> enable_speculative_decoding =
        GetOptionalBoolean(env, enable_speculative_decoding_obj);
    if (!enable_speculative_decoding.has_value()) return true;
    runtime_mode = *enable_speculative_decoding
                       ? litert::lm::SpeculativeDecodingMode::kOn
                       : litert::lm::SpeculativeDecodingMode::kOff;
  }
  litert::lm::SpeculativeDecodingConfig speculative_decoding_config =
      config.GetSpeculativeDecodingConfig();
  speculative_decoding_config.mode = runtime_mode;
  config.SetSpeculativeDecodingConfig(speculative_decoding_config);
  return true;
}

// Sets the speculative decoding lenience of `config` (an `EngineSettings` or a
// `SessionConfig`) from the optional `lenience_obj` (boxed Float). Leaves
// `config` unchanged when it is null. The runtime validates the value.
template <typename ConfigT>
void ApplyOptionalSpeculativeLenience(JNIEnv* env, jobject lenience_obj,
                                      ConfigT& config) {
  std::optional<float> lenience = GetOptionalFloat(env, lenience_obj);
  if (!lenience.has_value()) return;
  litert::lm::SpeculativeDecodingConfig speculative_decoding_config =
      config.GetSpeculativeDecodingConfig();
  speculative_decoding_config.lenience = *lenience;
  config.SetSpeculativeDecodingConfig(speculative_decoding_config);
}

// Experimental. Sets whether the GPU backend uses the IrModel initialization
// pipeline on the main, vision and audio executors of `settings` from the
// optional `gpu_use_ir_model_obj` (boxed Boolean). Leaves `settings` unchanged
// when it is null. Only executors on the GPU backend read the value.
void ApplyOptionalGpuUseIrModel(JNIEnv* env, jobject gpu_use_ir_model_obj,
                                EngineSettings& settings) {
  std::optional<bool> gpu_use_ir_model =
      GetOptionalBoolean(env, gpu_use_ir_model_obj);
  if (!gpu_use_ir_model.has_value()) return;
  settings.GetMutableMainExecutorSettings().SetUseIrModel(gpu_use_ir_model);
  if (auto& vision_settings = settings.GetMutableVisionExecutorSettings();
      vision_settings.has_value()) {
    vision_settings->SetUseIrModel(gpu_use_ir_model);
  }
  if (auto& audio_settings = settings.GetMutableAudioExecutorSettings();
      audio_settings.has_value()) {
    audio_settings->SetUseIrModel(gpu_use_ir_model);
  }
}

std::optional<litert::lm::DataProcessorArguments> GetDataProcessorArguments(
    JNIEnv* env, Conversation* conversation, jobject visual_token_budget_obj) {
  std::optional<int> budget = GetOptionalInt(env, visual_token_budget_obj);
  if (budget.has_value()) {
    bool is_gemma4 = conversation->GetConfig()
                         .GetSessionConfig()
                         .GetLlmModelType()
                         .has_gemma4();
    if (is_gemma4) {
      return litert::lm::Gemma4DataProcessorArguments{.visual_token_budget =
                                                          budget};
    }
  }
  return std::nullopt;
}

// Calls a model info C API accessor that returns a status code and writes its
// result to an out-parameter. The Kotlin model info API predates status codes:
// on any failure, including a value the model does not define
// (kLiteRtLmStatusNotFound), it expects the legacy sentinel `fallback`.
template <typename T, typename Fn>
T GetModelInfoValue(T fallback, Fn&& fn) {
  T value = fallback;
  if (fn(&value) != kLiteRtLmStatusOk) {
    return fallback;
  }
  return value;
}

// Reads a two-pass `int32_t` array from a model info `*_selection` C API
// function. Returns nullptr if the model does not define the values or the call
// fails.
template <typename Fn>
jintArray GetModelInfoIntArray(JNIEnv* env, LiteRtLmLoadedFile* model_info,
                               Fn&& fn) {
  size_t count = 0;
  if (fn(model_info, nullptr, 0, &count) != kLiteRtLmStatusOk) {
    return nullptr;
  }
  std::vector<int32_t> lengths(count);
  size_t written = 0;
  if (fn(model_info, lengths.data(), count, &written) != kLiteRtLmStatusOk) {
    return nullptr;
  }
  const jsize size = static_cast<jsize>(std::min(count, written));
  jintArray result = env->NewIntArray(size);
  if (result == nullptr) {
    return nullptr;
  }
  env->SetIntArrayRegion(result, 0, size,
                         reinterpret_cast<const jint*>(lengths.data()));
  return result;
}

struct JniRangeFetcherContext {
  JavaVM* jvm = nullptr;
  ScopedGlobalRef<jobject> fetcher{static_cast<JavaVM*>(nullptr), nullptr};
  jmethodID fetch_mid = nullptr;
  absl::Mutex pending_exception_mu;
  ScopedGlobalRef<jthrowable> pending_exception ABSL_GUARDED_BY(
      pending_exception_mu){static_cast<JavaVM*>(nullptr), nullptr};
};

// Throws a Kotlin `LiteRtLmJniException` with `prefix` followed by the last
// error message of the C API, and the C API status code `status`, whose values
// match `absl::StatusCode`.
void ThrowModelSyncCError(JNIEnv* env, LiteRtLmStatusCode status,
                          absl::string_view prefix) {
  const char* err = litert_lm_get_last_error_message();
  std::string message =
      absl::StrCat(prefix, err != nullptr ? err : "unknown error");
  litert_lm_clear_last_error();

  // A failed call that reported OK, e.g. with a null output, is internal.
  const absl::StatusCode code = status == kLiteRtLmStatusOk
                                    ? absl::StatusCode::kInternal
                                    : static_cast<absl::StatusCode>(status);
  ThrowLiteRtLmJniException(env, code, message);
}

// Populates `*out_options` from nullable boxed JNI option objects.
// Leaves `*out_options == nullptr` when all fields are null so the C API
// uses its native defaults. Returns false if a Java exception was thrown.
bool CreateModelSyncOptionsFromJni(JNIEnv* env,
                                   jobject full_download_threshold_obj,
                                   LiteRtLmModelSyncOptions** out_options) {
  *out_options = nullptr;
  if (full_download_threshold_obj == nullptr) {
    return true;
  }
  std::optional<double> full_download_threshold =
      GetOptionalDouble(env, full_download_threshold_obj);
  if (env->ExceptionCheck()) return false;

  LiteRtLmModelSyncOptions* options = nullptr;
  if (litert_lm_model_sync_options_create(&options) != kLiteRtLmStatusOk ||
      options == nullptr) {
    ThrowLiteRtLmJniException(env, absl::StatusCode::kInternal,
                              "Failed to create ModelSync options.");
    return false;
  }
  if (full_download_threshold.has_value()) {
    LiteRtLmStatusCode status =
        litert_lm_model_sync_options_set_full_download_threshold(
            options, *full_download_threshold);
    if (status != kLiteRtLmStatusOk) {
      litert_lm_model_sync_options_delete(options);
      ThrowModelSyncCError(env, status, "Invalid full_download_threshold: ");
      return false;
    }
  }
  *out_options = options;
  return true;
}

bool PrepareModelSyncCall(JNIEnv* env, jobject fetcher,
                          jobject full_download_threshold,
                          JniRangeFetcherContext* out_ctx,
                          LiteRtLmModelSyncOptions** out_options) {
  if (fetcher == nullptr) {
    ThrowLiteRtLmJniException(env, absl::StatusCode::kInvalidArgument,
                              "RangeFetcher callback must not be null.");
    return false;
  }
  JavaVM* jvm = nullptr;
  if (env->GetJavaVM(&jvm) != JNI_OK || jvm == nullptr) {
    ThrowLiteRtLmJniException(env, absl::StatusCode::kInternal,
                              "Failed to retrieve JavaVM.");
    return false;
  }
  ScopedLocalRef<jclass> fetcher_cls(env, env->GetObjectClass(fetcher));
  jmethodID fetch_mid =
      fetcher_cls.get() != nullptr
          ? env->GetMethodID(fetcher_cls.get(), "fetch", "(JJJ)I")
          : nullptr;
  if (fetch_mid == nullptr) {
    if (!env->ExceptionCheck()) {
      ThrowLiteRtLmJniException(env, absl::StatusCode::kInternal,
                                "Failed to resolve JniRangeFetcher.fetch.");
    }
    return false;
  }
  ScopedGlobalRef<jobject> global_fetcher(env, fetcher);
  if (global_fetcher.get() == nullptr) {
    if (!env->ExceptionCheck()) {
      ThrowLiteRtLmJniException(env, absl::StatusCode::kInternal,
                                "Failed to retain JniRangeFetcher ref.");
    }
    return false;
  }
  out_ctx->jvm = jvm;
  out_ctx->fetcher = std::move(global_fetcher);
  out_ctx->fetch_mid = fetch_mid;
  return CreateModelSyncOptionsFromJni(env, full_download_threshold,
                                       out_options);
}

bool RethrowPendingFetcherException(JNIEnv* env, JniRangeFetcherContext& ctx) {
  absl::MutexLock lock(ctx.pending_exception_mu);
  if (ctx.pending_exception.get() == nullptr) {
    return false;
  }
  litert_lm_clear_last_error();
  env->Throw(ctx.pending_exception.get());
  ctx.pending_exception.reset();
  return true;
}

LiteRtLmStatusCode JniRangeFetcherTrampoline(
    uint64_t offset, uint64_t length, LiteRtLmModelSyncRangeWriter* writer,
    void* user_data) {
  if (length == 0) {
    return kLiteRtLmStatusOk;
  }
  constexpr uint64_t kMaxJlong =
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  if (offset > kMaxJlong || length > kMaxJlong ||
      offset > kMaxJlong - (length - 1)) {
    litert_lm_model_sync_range_writer_set_error(
        writer, "Requested byte range exceeds signed 64-bit JNI bounds.");
    return kLiteRtLmStatusOutOfRange;
  }
  auto* ctx = static_cast<JniRangeFetcherContext*>(user_data);
  if (ctx == nullptr || ctx->jvm == nullptr || ctx->fetcher.get() == nullptr ||
      ctx->fetch_mid == nullptr) {
    return kLiteRtLmStatusInvalidArgument;
  }
  bool attached = false;
  JNIEnv* env = GetJniEnvAndAttach(ctx->jvm, &attached);
  if (env == nullptr) {
    litert_lm_model_sync_range_writer_set_error(
        writer, "Failed to attach native thread to JVM.");
    return kLiteRtLmStatusInternal;
  }
  jint status = env->CallIntMethod(
      ctx->fetcher.get(), ctx->fetch_mid, static_cast<jlong>(offset),
      static_cast<jlong>(length), reinterpret_cast<jlong>(writer));
  LiteRtLmStatusCode result = kLiteRtLmStatusUnknown;
  if (env->ExceptionCheck()) {
    ScopedLocalRef<jthrowable> exc(env, env->ExceptionOccurred());
    env->ExceptionClear();
    if (exc.get() != nullptr) {
      absl::MutexLock lock(ctx->pending_exception_mu);
      if (ctx->pending_exception.get() == nullptr) {
        ctx->pending_exception = ScopedGlobalRef<jthrowable>(env, exc.get());
      }
    }
    litert_lm_model_sync_range_writer_set_error(
        writer, "Unhandled Java exception in JniRangeFetcher.");
    result = kLiteRtLmStatusUnknown;
  } else if (status >= static_cast<jint>(kLiteRtLmStatusOk) &&
             status <= static_cast<jint>(kLiteRtLmStatusUnauthenticated)) {
    result = static_cast<LiteRtLmStatusCode>(status);
  } else {
    litert_lm_model_sync_range_writer_set_error(
        writer, "JniRangeFetcher returned an invalid status code.");
    result = kLiteRtLmStatusUnknown;
  }
  if (attached) {
    ctx->jvm->DetachCurrentThread();
  }
  return result;
}

}  // namespace

extern "C" {

LITERTLM_JNIEXPORT void JNICALL
Java_com_google_ai_edge_litertlm_NativeLibraryLoader_nativeCheckLoaded(
    JNIEnv* env, jclass thiz) {}

LITERTLM_JNIEXPORT void JNICALL JNI_METHOD(nativeSetMinLogSeverity)(
    JNIEnv* env, jclass thiz, jint log_severity) {
  litert::lm::SetMinLogSeverity(
      static_cast<litert::lm::LogSeverity>(log_severity));
}

LITERTLM_JNIEXPORT jlong JNICALL JNI_METHOD(nativeCreateEngine)(
    JNIEnv* env, jclass thiz, jstring model_path, jstring backend,
    jstring vision_backend, jstring audio_backend, jint max_num_tokens,
    jint max_num_images, jstring cache_dir, jboolean enable_benchmark,
    jobject enable_speculative_decoding, jstring main_npu_native_library_dir,
    jstring vision_npu_native_library_dir, jstring audio_npu_native_library_dir,
    jint main_backend_num_threads, jint audio_backend_num_threads,
    jint max_vision_tokens_per_image, jint activation_data_type,
    jobject enable_ynnpack, jobject speculative_decoding_mode,
    jobject speculative_lenience, jobject gpu_use_ir_model,
    jobject enable_neon_for_npu_greedy_sampling,
    jobject use_hw_masking_for_npu, jobject use_hw_cache_update_for_npu,
    jobject use_hw_ple_for_npu) {
  const char* model_path_chars = env->GetStringUTFChars(model_path, nullptr);
  std::string model_path_str(model_path_chars);
  env->ReleaseStringUTFChars(model_path, model_path_chars);

  if (!FileExists(model_path_str)) {
    ThrowLiteRtLmJniException(env, absl::StatusCode::kNotFound,
                              "Model file not found: " + model_path_str);
    return 0;
  }

  auto model_assets = ModelAssets::Create(model_path_str);
  if (!model_assets.ok()) {
    ThrowLiteRtLmJniException(
        env, model_assets.status(),
        "Failed to create model assets: " + model_assets.status().ToString());
    return 0;
  }

  const char* backend_chars = env->GetStringUTFChars(backend, nullptr);
  std::string backend_str(backend_chars);
  env->ReleaseStringUTFChars(backend, backend_chars);

  // An empty main backend lets the engine choose its default.
  absl::StatusOr<litert::lm::Backend> backend_enum =
      backend_str.empty() ? litert::lm::Backend::UNSPECIFIED
                          : litert::lm::GetBackendFromString(backend_str);
  if (!backend_enum.ok()) {
    ThrowLiteRtLmJniException(env, backend_enum.status(),
                              backend_enum.status().ToString());
    return 0;
  }

  const char* vision_backend_chars =
      env->GetStringUTFChars(vision_backend, nullptr);
  std::string vision_backend_str(vision_backend_chars);
  env->ReleaseStringUTFChars(vision_backend, vision_backend_chars);

  std::optional<Backend> vision_backend_optional = std::nullopt;
  if (!vision_backend_str.empty()) {
    auto vision_backend_enum =
        litert::lm::GetBackendFromString(vision_backend_str);
    if (!vision_backend_enum.ok()) {
      ThrowLiteRtLmJniException(env, vision_backend_enum.status(),
                                vision_backend_enum.status().ToString());
      return 0;
    }

    vision_backend_optional = vision_backend_enum.value();
  }

  const char* audio_backend_chars =
      env->GetStringUTFChars(audio_backend, nullptr);
  std::string audio_backend_str(audio_backend_chars);
  env->ReleaseStringUTFChars(audio_backend, audio_backend_chars);

  std::optional<Backend> audio_backend_optional = std::nullopt;
  if (!audio_backend_str.empty()) {
    auto audio_backend_enum =
        litert::lm::GetBackendFromString(audio_backend_str);
    if (!audio_backend_enum.ok()) {
      ThrowLiteRtLmJniException(env, audio_backend_enum.status(),
                                audio_backend_enum.status().ToString());
      return 0;
    }

    audio_backend_optional = audio_backend_enum.value();
  }

  auto settings = EngineSettings::CreateDefault(*model_assets, *backend_enum,
                                                vision_backend_optional,
                                                audio_backend_optional);
  if (!settings.ok()) {
    ThrowLiteRtLmJniException(
        env, settings.status(),
        "Failed to create engine settings: " + settings.status().ToString());
    return 0;
  }

  const char* cache_dir_chars = env->GetStringUTFChars(cache_dir, nullptr);
  std::string cache_dir_str(cache_dir_chars);
  env->ReleaseStringUTFChars(cache_dir, cache_dir_chars);
  if (!cache_dir_str.empty()) {
    settings->GetMutableMainExecutorSettings().SetCacheDir(cache_dir_str);
    if (vision_backend_optional.has_value()) {
      settings->GetMutableVisionExecutorSettings()->SetCacheDir(cache_dir_str);
    }
    if (audio_backend_optional.has_value()) {
      settings->GetMutableAudioExecutorSettings()->SetCacheDir(cache_dir_str);
    }
  }

  const char* main_npu_native_library_dir_chars =
      env->GetStringUTFChars(main_npu_native_library_dir, nullptr);
  std::string main_npu_native_library_dir_str(
      main_npu_native_library_dir_chars);
  env->ReleaseStringUTFChars(main_npu_native_library_dir,
                             main_npu_native_library_dir_chars);
  if (!main_npu_native_library_dir_str.empty()) {
    settings->GetMutableMainExecutorSettings().SetLitertDispatchLibDir(
        main_npu_native_library_dir_str);
  }

  const char* vision_npu_native_library_dir_chars =
      env->GetStringUTFChars(vision_npu_native_library_dir, nullptr);
  std::string vision_npu_native_library_dir_str(
      vision_npu_native_library_dir_chars);
  env->ReleaseStringUTFChars(vision_npu_native_library_dir,
                             vision_npu_native_library_dir_chars);
  if (!vision_npu_native_library_dir_str.empty() &&
      vision_backend_optional.has_value()) {
    settings->GetMutableVisionExecutorSettings()->SetLitertDispatchLibDir(
        vision_npu_native_library_dir_str);
  }

  const char* audio_npu_native_library_dir_chars =
      env->GetStringUTFChars(audio_npu_native_library_dir, nullptr);
  std::string audio_npu_native_library_dir_str(
      audio_npu_native_library_dir_chars);
  env->ReleaseStringUTFChars(audio_npu_native_library_dir,
                             audio_npu_native_library_dir_chars);
  if (!audio_npu_native_library_dir_str.empty() &&
      audio_backend_optional.has_value()) {
    settings->GetMutableAudioExecutorSettings()->SetLitertDispatchLibDir(
        audio_npu_native_library_dir_str);
  }

  if (max_num_tokens > 0) {
    settings->GetMutableMainExecutorSettings().SetMaxNumTokens(max_num_tokens);
  }
  if (max_num_images > 0) {
    settings->GetMutableMainExecutorSettings().SetMaxNumImages(max_num_images);
  }

  if (main_backend_num_threads > 0) {
    auto cpu_config = settings->GetMutableMainExecutorSettings()
                          .MutableBackendConfig<litert::lm::CpuConfig>();
    if (cpu_config.ok()) {
      litert::lm::CpuConfig config = *cpu_config;
      config.number_of_threads = main_backend_num_threads;
      settings->GetMutableMainExecutorSettings().SetBackendConfig(config);
    }
  }

  if (audio_backend_optional.has_value() && audio_backend_num_threads > 0) {
    settings->GetMutableAudioExecutorSettings()->SetNumThreads(
        audio_backend_num_threads);
  }

  if (enable_benchmark) {
    settings->GetMutableBenchmarkParams();
  }

  if (!ApplyOptionalSpeculativeDecodingMode(env, speculative_decoding_mode,
                                            enable_speculative_decoding,
                                            *settings)) {
    return 0;
  }
  ApplyOptionalSpeculativeLenience(env, speculative_lenience, *settings);

  if (max_vision_tokens_per_image > 0) {
    settings->SetMaxVisionTokensPerImage(max_vision_tokens_per_image);
  }

  if (activation_data_type >= 0) {
    auto data_type = ConvertActivationDataType(activation_data_type);
    if (!data_type.ok()) {
      ThrowLiteRtLmJniException(env, data_type.status(),
                                data_type.status().ToString());
      return 0;
    }
    settings->GetMutableMainExecutorSettings().SetActivationDataType(
        *data_type);
    if (vision_backend_optional.has_value()) {
      settings->GetMutableVisionExecutorSettings()->SetActivationDataType(
          *data_type);
    }
    if (audio_backend_optional.has_value()) {
      settings->GetMutableAudioExecutorSettings()->SetActivationDataType(
          *data_type);
    }
  }

  if (std::optional<bool> enable_ynnpack_opt =
          GetOptionalBoolean(env, enable_ynnpack);
      enable_ynnpack_opt.has_value()) {
    if (auto cpu_config = settings->GetMutableMainExecutorSettings()
                              .MutableBackendConfig<litert::lm::CpuConfig>();
        cpu_config.ok()) {
      cpu_config->enable_ynnpack = *enable_ynnpack_opt;
      settings->GetMutableMainExecutorSettings().SetBackendConfig(*cpu_config);
    }
  }

  ApplyOptionalGpuUseIrModel(env, gpu_use_ir_model, *settings);

  if (auto npu_config = settings->GetMutableMainExecutorSettings()
                            .MutableBackendConfig<litert::lm::NpuConfig>();
      npu_config.ok()) {
    npu_config->enable_neon_for_npu_greedy_sampling =
        GetOptionalBoolean(env, enable_neon_for_npu_greedy_sampling);
    npu_config->use_hw_masking_for_npu =
        GetOptionalBoolean(env, use_hw_masking_for_npu);
    npu_config->use_hw_cache_update_for_npu =
        GetOptionalBoolean(env, use_hw_cache_update_for_npu);
    npu_config->use_hw_ple_for_npu =
        GetOptionalBoolean(env, use_hw_ple_for_npu);
    settings->GetMutableMainExecutorSettings().SetBackendConfig(*npu_config);
  }
  auto engine = EngineFactory::CreateDefault(*settings);
  if (!engine.ok()) {
    ThrowLiteRtLmJniException(
        env, engine.status(),
        "Failed to create engine: " + engine.status().ToString());
    return 0;
  }

  return reinterpret_cast<jlong>(engine->release());
}

LITERTLM_JNIEXPORT jlong JNICALL JNI_METHOD(nativeCreateBenchmark)(
    JNIEnv* env, jclass thiz, jstring model_path, jstring backend,
    jstring vision_backend, jstring audio_backend, jint prefill_tokens,
    jint decode_tokens, jstring cache_dir, jstring main_npu_native_library_dir,
    jstring vision_npu_native_library_dir, jstring audio_npu_native_library_dir,
    jobject enable_speculative_decoding, jobject enable_ynnpack,
    jint max_num_tokens, jobject speculative_decoding_mode,
    jobject speculative_lenience, jobject gpu_use_ir_model,
    jobject enable_neon_for_npu_greedy_sampling,
    jobject use_hw_masking_for_npu, jobject use_hw_cache_update_for_npu,
    jobject use_hw_ple_for_npu) {
  const char* model_path_chars = env->GetStringUTFChars(model_path, nullptr);
  std::string model_path_str(model_path_chars);
  env->ReleaseStringUTFChars(model_path, model_path_chars);

  if (!FileExists(model_path_str)) {
    ThrowLiteRtLmJniException(env, absl::StatusCode::kNotFound,
                              "Model file not found: " + model_path_str);
    return 0;
  }

  auto model_assets = ModelAssets::Create(model_path_str);
  if (!model_assets.ok()) {
    ThrowLiteRtLmJniException(
        env, model_assets.status(),
        "Failed to create model assets: " + model_assets.status().ToString());
    return 0;
  }

  const char* backend_chars = env->GetStringUTFChars(backend, nullptr);
  std::string backend_str(backend_chars);
  env->ReleaseStringUTFChars(backend, backend_chars);

  auto backend_enum = litert::lm::GetBackendFromString(backend_str);
  if (!backend_enum.ok()) {
    ThrowLiteRtLmJniException(env, backend_enum.status(),
                              backend_enum.status().ToString());
    return 0;
  }

  const char* vision_backend_chars =
      env->GetStringUTFChars(vision_backend, nullptr);
  std::string vision_backend_str(vision_backend_chars);
  env->ReleaseStringUTFChars(vision_backend, vision_backend_chars);

  std::optional<Backend> vision_backend_optional = std::nullopt;
  if (!vision_backend_str.empty()) {
    auto vision_backend_enum =
        litert::lm::GetBackendFromString(vision_backend_str);
    if (!vision_backend_enum.ok()) {
      ThrowLiteRtLmJniException(env, vision_backend_enum.status(),
                                vision_backend_enum.status().ToString());
      return 0;
    }

    vision_backend_optional = vision_backend_enum.value();
  }

  const char* audio_backend_chars =
      env->GetStringUTFChars(audio_backend, nullptr);
  std::string audio_backend_str(audio_backend_chars);
  env->ReleaseStringUTFChars(audio_backend, audio_backend_chars);

  std::optional<Backend> audio_backend_optional = std::nullopt;
  if (!audio_backend_str.empty()) {
    auto audio_backend_enum =
        litert::lm::GetBackendFromString(audio_backend_str);
    if (!audio_backend_enum.ok()) {
      ThrowLiteRtLmJniException(env, audio_backend_enum.status(),
                                audio_backend_enum.status().ToString());
      return 0;
    }

    audio_backend_optional = audio_backend_enum.value();
  }

  auto settings = EngineSettings::CreateDefault(*model_assets, *backend_enum,
                                                vision_backend_optional,
                                                audio_backend_optional);
  if (!settings.ok()) {
    ThrowLiteRtLmJniException(
        env, settings.status(),
        "Failed to create engine settings: " + settings.status().ToString());
    return 0;
  }

  const char* cache_dir_chars = env->GetStringUTFChars(cache_dir, nullptr);
  std::string cache_dir_str(cache_dir_chars);
  env->ReleaseStringUTFChars(cache_dir, cache_dir_chars);
  if (!cache_dir_str.empty()) {
    settings->GetMutableMainExecutorSettings().SetCacheDir(cache_dir_str);
    if (vision_backend_optional.has_value()) {
      settings->GetMutableVisionExecutorSettings()->SetCacheDir(cache_dir_str);
    }
    if (audio_backend_optional.has_value()) {
      settings->GetMutableAudioExecutorSettings()->SetCacheDir(cache_dir_str);
    }
  }

  const char* main_npu_native_library_dir_chars =
      env->GetStringUTFChars(main_npu_native_library_dir, nullptr);
  std::string main_npu_native_library_dir_str(
      main_npu_native_library_dir_chars);
  env->ReleaseStringUTFChars(main_npu_native_library_dir,
                             main_npu_native_library_dir_chars);
  if (!main_npu_native_library_dir_str.empty()) {
    settings->GetMutableMainExecutorSettings().SetLitertDispatchLibDir(
        main_npu_native_library_dir_str);
  }

  const char* vision_npu_native_library_dir_chars =
      env->GetStringUTFChars(vision_npu_native_library_dir, nullptr);
  std::string vision_npu_native_library_dir_str(
      vision_npu_native_library_dir_chars);
  env->ReleaseStringUTFChars(vision_npu_native_library_dir,
                             vision_npu_native_library_dir_chars);
  if (!vision_npu_native_library_dir_str.empty() &&
      vision_backend_optional.has_value()) {
    settings->GetMutableVisionExecutorSettings()->SetLitertDispatchLibDir(
        vision_npu_native_library_dir_str);
  }

  const char* audio_npu_native_library_dir_chars =
      env->GetStringUTFChars(audio_npu_native_library_dir, nullptr);
  std::string audio_npu_native_library_dir_str(
      audio_npu_native_library_dir_chars);
  env->ReleaseStringUTFChars(audio_npu_native_library_dir,
                             audio_npu_native_library_dir_chars);
  if (!audio_npu_native_library_dir_str.empty() &&
      audio_backend_optional.has_value()) {
    settings->GetMutableAudioExecutorSettings()->SetLitertDispatchLibDir(
        audio_npu_native_library_dir_str);
  }

  if (!ApplyOptionalSpeculativeDecodingMode(env, speculative_decoding_mode,
                                            enable_speculative_decoding,
                                            *settings)) {
    return 0;
  }
  ApplyOptionalSpeculativeLenience(env, speculative_lenience, *settings);

  if (std::optional<bool> enable_ynnpack_opt =
          GetOptionalBoolean(env, enable_ynnpack);
      enable_ynnpack_opt.has_value()) {
    if (auto cpu_config = settings->GetMutableMainExecutorSettings()
                              .MutableBackendConfig<litert::lm::CpuConfig>();
        cpu_config.ok()) {
      cpu_config->enable_ynnpack = *enable_ynnpack_opt;
      settings->GetMutableMainExecutorSettings().SetBackendConfig(*cpu_config);
    }
  }

  ApplyOptionalGpuUseIrModel(env, gpu_use_ir_model, *settings);

  if (auto npu_config = settings->GetMutableMainExecutorSettings()
                            .MutableBackendConfig<litert::lm::NpuConfig>();
      npu_config.ok()) {
    npu_config->enable_neon_for_npu_greedy_sampling =
        GetOptionalBoolean(env, enable_neon_for_npu_greedy_sampling);
    npu_config->use_hw_masking_for_npu =
        GetOptionalBoolean(env, use_hw_masking_for_npu);
    npu_config->use_hw_cache_update_for_npu =
        GetOptionalBoolean(env, use_hw_cache_update_for_npu);
    npu_config->use_hw_ple_for_npu =
        GetOptionalBoolean(env, use_hw_ple_for_npu);
    settings->GetMutableMainExecutorSettings().SetBackendConfig(*npu_config);
  }
  auto& benchmark_params = settings->GetMutableBenchmarkParams();
  benchmark_params.set_num_prefill_tokens(prefill_tokens);
  benchmark_params.set_num_decode_tokens(decode_tokens);

  if (max_num_tokens > 0) {
    settings->GetMutableMainExecutorSettings().SetMaxNumTokens(max_num_tokens);
  }

  auto engine = EngineFactory::CreateDefault(*settings);
  if (!engine.ok()) {
    ThrowLiteRtLmJniException(
        env, engine.status(),
        "Failed to create engine: " + engine.status().ToString());
    return 0;
  }

  return reinterpret_cast<jlong>(engine->release());
}

LITERTLM_JNIEXPORT void JNICALL
JNI_METHOD(nativeDeleteEngine)(JNIEnv* env, jclass thiz, jlong engine_pointer) {
  delete reinterpret_cast<Engine*>(engine_pointer);
}

LITERTLM_JNIEXPORT jlong JNICALL JNI_METHOD(nativeCreateSession)(
    JNIEnv* env, jclass thiz, jlong engine_pointer, jobject sampler_config_obj,
    jstring lora_path_str, jstring audio_lora_path_str,
    jobject enable_speculative_decoding, jobject speculative_decoding_mode,
    jobject speculative_lenience, jobject max_output_tokens_obj,
    jobject apply_prompt_template_obj) {
  auto session_config = SessionConfig::CreateDefault();
  if (!ApplyOptionalSpeculativeDecodingMode(env, speculative_decoding_mode,
                                            enable_speculative_decoding,
                                            session_config)) {
    return 0;
  }
  ApplyOptionalSpeculativeLenience(env, speculative_lenience, session_config);

  if (std::optional<int> max_output_tokens =
          GetOptionalInt(env, max_output_tokens_obj);
      max_output_tokens.has_value()) {
    session_config.SetMaxOutputTokens(*max_output_tokens);
  }
  if (std::optional<bool> apply_prompt_template =
          GetOptionalBoolean(env, apply_prompt_template_obj);
      apply_prompt_template.has_value()) {
    session_config.SetApplyPromptTemplateInSession(*apply_prompt_template);
  }

  if (sampler_config_obj != nullptr) {
    session_config.GetMutableSamplerParams() =
        CreateSamplerParamsFromJni(env, sampler_config_obj);
  }

  if (lora_path_str != nullptr) {
    const char* lora_path = env->GetStringUTFChars(lora_path_str, nullptr);
    auto lora_file = ::litert::ScopedFile::Open(lora_path);
    env->ReleaseStringUTFChars(lora_path_str, lora_path);
    if (!lora_file.ok()) {
      ThrowLiteRtLmJniException(
          env, lora_file.status(),
          "Failed to open LoRA file: " + lora_file.status().ToString());
      return 0;
    }
    session_config.SetScopedLoraFile(
        std::make_shared<::litert::ScopedFile>(std::move(*lora_file)));
  }

  if (audio_lora_path_str != nullptr) {
    const char* audio_lora_path =
        env->GetStringUTFChars(audio_lora_path_str, nullptr);
    auto audio_lora_file = ::litert::ScopedFile::Open(audio_lora_path);
    env->ReleaseStringUTFChars(audio_lora_path_str, audio_lora_path);
    if (!audio_lora_file.ok()) {
      ThrowLiteRtLmJniException(env, audio_lora_file.status(),
                                "Failed to open Audio LoRA file: " +
                                    audio_lora_file.status().ToString());
      return 0;
    }
    session_config.SetAudioScopedLoraFile(
        std::make_shared<::litert::ScopedFile>(std::move(*audio_lora_file)));
  }

  Engine* engine = reinterpret_cast<Engine*>(engine_pointer);
  if (engine->GetEngineSettings().GetAudioExecutorSettings().has_value()) {
    session_config.SetAudioModalityEnabled(true);
  }
  if (engine->GetEngineSettings().GetVisionExecutorSettings().has_value()) {
    session_config.SetVisionModalityEnabled(true);
  }

  auto session = engine->CreateSession(session_config);
  if (!session.ok()) {
    ThrowLiteRtLmJniException(
        env, session.status(),
        "Failed to create session: " + session.status().ToString());
    return 0;
  }
  return reinterpret_cast<jlong>(session->release());
}

LITERTLM_JNIEXPORT void JNICALL JNI_METHOD(nativeDeleteSession)(
    JNIEnv* env, jclass thiz, jlong session_pointer) {
  delete reinterpret_cast<Engine::Session*>(session_pointer);
}

LITERTLM_JNIEXPORT jlong JNICALL JNI_METHOD(nativeCloneSession)(
    JNIEnv* env, jclass thiz, jlong session_pointer) {
  Engine::Session* session =
      reinterpret_cast<Engine::Session*>(session_pointer);
  auto cloned_session = session->Clone();
  if (!cloned_session.ok()) {
    ThrowLiteRtLmJniException(env, cloned_session.status(),
                              absl::StrCat("Failed to clone session: ",
                                           cloned_session.status().ToString()));
    return 0;
  }
  return reinterpret_cast<jlong>(cloned_session->release());
}

LITERTLM_JNIEXPORT void JNICALL JNI_METHOD(nativeRunPrefill)(
    JNIEnv* env, jclass thiz, jlong session_pointer, jobjectArray input_data) {
  Engine::Session* session =
      reinterpret_cast<Engine::Session*>(session_pointer);

  std::vector<InputData> contents = GetNativeInputData(env, input_data);
  // return if there is pending exceptions (e.g., if ThrowLiteRtLmJniException
  // called.)
  if (env->ExceptionCheck()) {
    return;
  }

  auto status = session->RunPrefill(contents);

  if (!status.ok()) {
    ThrowLiteRtLmJniException(env, status,
                              "Failed to run prefill: " + status.ToString());
  }
}

LITERTLM_JNIEXPORT jstring JNICALL
JNI_METHOD(nativeRunDecode)(JNIEnv* env, jclass thiz, jlong session_pointer) {
  Engine::Session* session =
      reinterpret_cast<Engine::Session*>(session_pointer);

  auto responses = session->RunDecode();

  if (!responses.ok()) {
    ThrowLiteRtLmJniException(
        env, responses.status(),
        "Failed to run decode: " + responses.status().ToString());
    return nullptr;
  }

  if (responses->GetTexts().size() != 1) {
    ThrowLiteRtLmJniException(
        env, absl::StatusCode::kInternal,
        "Number of output candidates should be 1, but got " +
            std::to_string(responses->GetTexts().size()));
    return nullptr;
  }

  return NewStringStandardUTF(env, responses->GetTexts()[0]);
}

LITERTLM_JNIEXPORT void JNICALL JNI_METHOD(nativeRunDecodeAsync)(
    JNIEnv* env, jclass thiz, jlong session_pointer, jobject callback) {
  JavaVM* jvm = nullptr;
  if (env->GetJavaVM(&jvm) != JNI_OK) {
    ThrowLiteRtLmJniException(env, absl::StatusCode::kInternal,
                              "Failed to get JavaVM");
    return;
  }

  Engine::Session* session =
      reinterpret_cast<Engine::Session*>(session_pointer);

  auto task_controller =
      session->RunDecodeAsync(CreateSessionStreamCallback(env, jvm, callback));

  if (!task_controller.ok()) {
    ThrowLiteRtLmJniException(env, task_controller.status(),
                              absl::StrCat("Failed to start RunDecodeAsync: ",
                                           task_controller.status()));
  }
}

LITERTLM_JNIEXPORT jstring JNICALL JNI_METHOD(nativeGenerateContent)(
    JNIEnv* env, jclass thiz, jlong session_pointer, jobjectArray input_data) {
  Engine::Session* session =
      reinterpret_cast<Engine::Session*>(session_pointer);

  std::vector<InputData> contents = GetNativeInputData(env, input_data);
  // return if there is pending exceptions (e.g., if ThrowLiteRtLmJniException
  // called.)
  if (env->ExceptionCheck()) {
    return nullptr;
  }

  auto responses = session->GenerateContent(contents);

  if (!responses.ok()) {
    ThrowLiteRtLmJniException(
        env, responses.status(),
        "Failed to generate content: " + responses.status().ToString());
    return nullptr;
  }

  if (responses->GetTexts().empty()) {
    return env->NewStringUTF("");
  }

  return NewStringStandardUTF(env, responses->GetTexts()[0]);
}

LITERTLM_JNIEXPORT void JNICALL JNI_METHOD(nativeGenerateContentStream)(
    JNIEnv* env, jclass thiz, jlong session_pointer, jobjectArray input_data,
    jobject callback) {
  JavaVM* jvm = nullptr;
  if (env->GetJavaVM(&jvm) != JNI_OK) {
    ThrowLiteRtLmJniException(env, absl::StatusCode::kInternal,
                              "Failed to get JavaVM");
    return;
  }

  Engine::Session* session =
      reinterpret_cast<Engine::Session*>(session_pointer);

  std::vector<InputData> contents = GetNativeInputData(env, input_data);
  if (env->ExceptionCheck()) {
    return;
  }

  auto status = session->GenerateContentStream(
      contents, CreateSessionStreamCallback(env, jvm, callback));

  if (!status.ok()) {
    ThrowLiteRtLmJniException(
        env, status,
        "Failed to start GenerateContentStream: " + status.ToString());
  }
}

LITERTLM_JNIEXPORT jobject JNICALL JNI_METHOD(nativeRunTextScoring)(
    JNIEnv* env, jclass thiz, jlong session_pointer, jobjectArray targets,
    jboolean store_token_lengths) {
  Engine::Session* session =
      reinterpret_cast<Engine::Session*>(session_pointer);

  const jsize num_targets = env->GetArrayLength(targets);
  std::vector<std::string> target_strings;
  target_strings.reserve(num_targets);
  for (jsize i = 0; i < num_targets; ++i) {
    ScopedLocalRef<jstring> target(
        env, static_cast<jstring>(env->GetObjectArrayElement(targets, i)));
    // Standard UTF-8, so that non-BMP characters (e.g. emojis) are scored as
    // the tokenizer expects them.
    std::string target_string;
    if (!JStringToStandardUtf8(env, target.get(), /*allow_nul=*/true,
                               &target_string)) {
      return nullptr;
    }
    target_strings.push_back(std::move(target_string));
  }
  std::vector<absl::string_view> target_views(target_strings.begin(),
                                              target_strings.end());

  auto responses =
      session->RunTextScoring(target_views, store_token_lengths == JNI_TRUE);
  if (!responses.ok()) {
    ThrowLiteRtLmJniException(
        env, responses.status(),
        absl::StrCat("Failed to run text scoring: ", responses.status()));
    return nullptr;
  }
  // A cancelled scoring task ends with an OK status and no scores.
  if (responses->GetTaskState() == litert::lm::TaskState::kCancelled) {
    ThrowLiteRtLmCancellationException(env, "Text scoring was cancelled.");
    return nullptr;
  }

  const std::vector<float>& scores = responses->GetScores();
  if (scores.size() != static_cast<size_t>(num_targets)) {
    ThrowLiteRtLmJniException(env, absl::StatusCode::kInternal,
                              absl::StrCat("Expected ", num_targets,
                                           " scores, but got ", scores.size()));
    return nullptr;
  }
  // Each JNI allocation or lookup below returns nullptr with a pending Java
  // exception on failure, e.g. an OutOfMemoryError, which is thrown when this
  // function returns.
  ScopedLocalRef<jfloatArray> scores_array(env,
                                           ToJavaFloatArray(env, scores));
  if (scores_array.get() == nullptr) return nullptr;

  // The token lengths are only returned if `store_token_lengths` is true.
  ScopedLocalRef<jintArray> token_lengths_array(env, nullptr);
  const std::optional<std::vector<int>>& token_lengths =
      responses->GetTokenLengths();
  if (token_lengths.has_value() &&
      token_lengths->size() == static_cast<size_t>(num_targets)) {
    std::vector<jint> values(token_lengths->begin(), token_lengths->end());
    token_lengths_array.reset(env->NewIntArray(num_targets));
    if (token_lengths_array.get() == nullptr) return nullptr;
    env->SetIntArrayRegion(token_lengths_array.get(), 0, num_targets,
                           values.data());
  }

  // The token scores are only returned if the runtime reports them.
  ScopedLocalRef<jobjectArray> token_scores_array(env, nullptr);
  const std::optional<std::vector<std::vector<float>>>& token_scores =
      responses->GetTokenScores();
  if (token_scores.has_value() &&
      token_scores->size() == static_cast<size_t>(num_targets)) {
    ScopedLocalRef<jclass> float_array_class(env, env->FindClass("[F"));
    if (float_array_class.get() == nullptr) return nullptr;
    token_scores_array.reset(
        env->NewObjectArray(num_targets, float_array_class.get(), nullptr));
    if (token_scores_array.get() == nullptr) return nullptr;
    for (jsize i = 0; i < num_targets; ++i) {
      ScopedLocalRef<jfloatArray> target_token_scores_array(
          env, ToJavaFloatArray(env, (*token_scores)[i]));
      if (target_token_scores_array.get() == nullptr) return nullptr;
      env->SetObjectArrayElement(token_scores_array.get(), i,
                                 target_token_scores_array.get());
    }
  }

  ClassAndMethod result_class_and_ctor = GetClassAndMethod(
      env, "com/google/ai/edge/litertlm/LiteRtLmJni$TextScoringResult",
      "<init>", "([F[I[[F)V");
  if (result_class_and_ctor.method_id == nullptr) return nullptr;
  return env->NewObject(result_class_and_ctor.clazz.get(),
                        result_class_and_ctor.method_id, scores_array.get(),
                        token_lengths_array.get(), token_scores_array.get());
}

LITERTLM_JNIEXPORT jobject JNICALL JNI_METHOD(nativeSessionGetBenchmarkInfo)(
    JNIEnv* env, jclass thiz, jlong session_pointer) {
  Engine::Session* session =
      reinterpret_cast<Engine::Session*>(session_pointer);

  auto benchmark_info = session->GetBenchmarkInfo();
  if (!benchmark_info.ok()) {
    ThrowLiteRtLmJniException(env, benchmark_info.status(),
                              absl::StrCat("Failed to get benchmark info: ",
                                           benchmark_info.status()));
    return nullptr;
  }

  return CreateBenchmarkInfoJni(env, *benchmark_info);
}

LITERTLM_JNIEXPORT void JNICALL JNI_METHOD(nativeCancelProcess)(
    JNIEnv* env, jclass thiz, jlong session_pointer) {
  Engine::Session* session =
      reinterpret_cast<Engine::Session*>(session_pointer);
  session->CancelProcess();
}

LITERTLM_JNIEXPORT jobject JNICALL
JNI_METHOD(nativeConversationGetBenchmarkInfo)(JNIEnv* env, jclass thiz,
                                               jlong conversation_pointer) {
  Conversation* conversation =
      reinterpret_cast<Conversation*>(conversation_pointer);

  auto benchmark_info = conversation->GetBenchmarkInfo();
  if (!benchmark_info.ok()) {
    ThrowLiteRtLmJniException(
        env, benchmark_info.status(),
        "Failed to get benchmark info: " + benchmark_info.status().ToString());
    return nullptr;
  }

  return CreateBenchmarkInfoJni(env, *benchmark_info);
}

LITERTLM_JNIEXPORT jint JNICALL JNI_METHOD(nativeConversationGetTokenCount)(
    JNIEnv* env, jclass thiz, jlong conversation_pointer) {
  Conversation* conversation =
      reinterpret_cast<Conversation*>(conversation_pointer);

  auto tokens_count = conversation->GetTokenCount();
  if (!tokens_count.ok()) {
    ThrowLiteRtLmJniException(
        env, tokens_count.status(),
        "Failed to get token count: " + tokens_count.status().ToString());
    return 0;
  }

  return *tokens_count;
}

LITERTLM_JNIEXPORT jlong JNICALL JNI_METHOD(nativeCreateConversation)(
    JNIEnv* env, jclass thiz, jlong engine_pointer, jobject sampler_config_obj,
    jstring messages_json_string, jstring tools_description_json_string,
    jstring channels_json_string, jstring extra_context_json_string,
    jboolean enable_constrained_decoding,
    jobject filter_channel_content_from_kv_cache_obj,
    jstring overwrite_prompt_template, jstring lora_path_str,
    jstring audio_lora_path_str, jboolean prefill_preface_on_init,
    jint max_output_token, jobject thinking_config_obj,
    jboolean enable_response_format, jobject enable_speculative_decoding,
    jobject speculative_decoding_mode, jobject speculative_lenience) {
  Engine* engine = reinterpret_cast<Engine*>(engine_pointer);

  // Create a native SessionConfig
  auto session_config = SessionConfig::CreateDefault();
  if (!ApplyOptionalSpeculativeDecodingMode(env, speculative_decoding_mode,
                                            enable_speculative_decoding,
                                            session_config)) {
    return 0;
  }
  ApplyOptionalSpeculativeLenience(env, speculative_lenience, session_config);
  if (max_output_token > 0) {
    session_config.SetMaxOutputTokens(max_output_token);
  }
  if (sampler_config_obj != nullptr) {
    session_config.GetMutableSamplerParams() =
        CreateSamplerParamsFromJni(env, sampler_config_obj);
  }

  if (lora_path_str != nullptr) {
    const char* lora_path = env->GetStringUTFChars(lora_path_str, nullptr);
    auto lora_file = ::litert::ScopedFile::Open(lora_path);
    env->ReleaseStringUTFChars(lora_path_str, lora_path);
    if (!lora_file.ok()) {
      ThrowLiteRtLmJniException(
          env, lora_file.status(),
          "Failed to open LoRA file: " + lora_file.status().ToString());
      return 0;
    }
    session_config.SetScopedLoraFile(
        std::make_shared<::litert::ScopedFile>(std::move(*lora_file)));
  }

  if (audio_lora_path_str != nullptr) {
    const char* audio_lora_path =
        env->GetStringUTFChars(audio_lora_path_str, nullptr);
    auto audio_lora_file = ::litert::ScopedFile::Open(audio_lora_path);
    env->ReleaseStringUTFChars(audio_lora_path_str, audio_lora_path);
    if (!audio_lora_file.ok()) {
      ThrowLiteRtLmJniException(env, audio_lora_file.status(),
                                "Failed to open Audio LoRA file: " +
                                    audio_lora_file.status().ToString());
      return 0;
    }
    session_config.SetAudioScopedLoraFile(
        std::make_shared<::litert::ScopedFile>(std::move(*audio_lora_file)));
  }

  if (engine->GetEngineSettings().GetAudioExecutorSettings().has_value()) {
    session_config.SetAudioModalityEnabled(true);
  }
  if (engine->GetEngineSettings().GetVisionExecutorSettings().has_value()) {
    session_config.SetVisionModalityEnabled(true);
  }

  // Create the Preface from the system instruction and tools.
  JsonPreface json_preface;

  const char* messages_chars =
      env->GetStringUTFChars(messages_json_string, nullptr);
  std::string messages_json_str(messages_chars);
  env->ReleaseStringUTFChars(messages_json_string, messages_chars);
  json_preface.messages = nlohmann::ordered_json::parse(messages_json_str);

  const char* tools_description_chars =
      env->GetStringUTFChars(tools_description_json_string, nullptr);
  auto tool_json = nlohmann::ordered_json::parse(tools_description_chars);
  env->ReleaseStringUTFChars(tools_description_json_string,
                             tools_description_chars);

  if (tool_json.is_array()) {
    nlohmann::ordered_json::array_t tool_json_array =
        tool_json.get<nlohmann::ordered_json::array_t>();
    json_preface.tools = tool_json_array;
  } else {
    ThrowLiteRtLmJniException(
        env, absl::StatusCode::kInvalidArgument,
        "tools_json should be a json array. Got: " + tool_json.dump());
    return 0;
  }

  nlohmann::ordered_json extra_context =
      GetExtraContextJson(env, extra_context_json_string);
  if (!extra_context.is_null() && !extra_context.empty()) {
    json_preface.extra_context = extra_context;
  }

  // Create a ConversationConfig::Builder
  auto conversation_config_builder =
      ConversationConfig::Builder()
          .SetSessionConfig(session_config)
          .SetPreface(json_preface)
          .SetEnableConstrainedDecoding(enable_constrained_decoding)
          .SetPrefillPrefaceOnInit(prefill_preface_on_init);

  if (filter_channel_content_from_kv_cache_obj != nullptr) {
    jclass boolean_class = env->FindClass("java/lang/Boolean");
    jmethodID boolean_value_mid =
        env->GetMethodID(boolean_class, "booleanValue", "()Z");
    jboolean filter_val = env->CallBooleanMethod(
        filter_channel_content_from_kv_cache_obj, boolean_value_mid);
    env->DeleteLocalRef(boolean_class);
    conversation_config_builder.SetFilterChannelContentFromKvCache(filter_val);
  }

  if (enable_response_format) {
    conversation_config_builder.SetConstraintProviderConfig(
        litert::lm::LlGuidanceConfig());
  }

  // Set the channels, if provided.
  // If channels is nullptr, the Conversation will use the channels defined in
  // the LlmMetadata or the default channels for the model type.
  // If channels is an empty array, channels will be disabled.
  if (channels_json_string != nullptr) {
    const char* channels_chars =
        env->GetStringUTFChars(channels_json_string, nullptr);
    std::string channels_json_str(channels_chars);
    env->ReleaseStringUTFChars(channels_json_string, channels_chars);
    auto channels_json = nlohmann::ordered_json::parse(channels_json_str);

    std::vector<litert::lm::Channel> channels;
    if (channels_json.is_array()) {
      for (const auto& channel_item : channels_json) {
        channels.push_back({channel_item["channel_name"].get<std::string>(),
                            channel_item["start"].get<std::string>(),
                            channel_item["end"].get<std::string>()});
      }
    }
    conversation_config_builder.SetChannels(channels);
  }

  // Set the overwrite prompt template, if provided.
  if (overwrite_prompt_template != nullptr) {
    const char* overwrite_prompt_template_chars =
        env->GetStringUTFChars(overwrite_prompt_template, nullptr);
    std::string overwrite_prompt_template_str(overwrite_prompt_template_chars);
    env->ReleaseStringUTFChars(overwrite_prompt_template,
                               overwrite_prompt_template_chars);
    if (!overwrite_prompt_template_str.empty()) {
      conversation_config_builder.SetOverwritePromptTemplate(
          litert::lm::PromptTemplate(overwrite_prompt_template_str));
    }
  }

  // Set the thinking config, if provided.
  if (thinking_config_obj != nullptr) {
    conversation_config_builder.SetThinkingConfig(
        CreateThinkingConfigFromJni(env, thinking_config_obj));
  }

  // Build the conversation
  auto conversation_config = conversation_config_builder.Build(*engine);

  if (!conversation_config.ok()) {
    ThrowLiteRtLmJniException(env, conversation_config.status(),
                              "Failed to create conversation config: " +
                                  conversation_config.status().ToString());
    return 0;
  }
  auto conversation = Conversation::Create(*engine, *conversation_config);
  if (!conversation.ok()) {
    ThrowLiteRtLmJniException(
        env, conversation.status(),
        "Failed to create conversation: " + conversation.status().ToString());
    return 0;
  }

  return reinterpret_cast<jlong>(conversation->release());
}

LITERTLM_JNIEXPORT void JNICALL JNI_METHOD(nativeDeleteConversation)(
    JNIEnv* env, jclass thiz, jlong conversation_pointer) {
  delete reinterpret_cast<Conversation*>(conversation_pointer);
}

LITERTLM_JNIEXPORT jlong JNICALL JNI_METHOD(nativeCloneConversation)(
    JNIEnv* env, jclass thiz, jlong conversation_pointer) {
  Conversation* conversation =
      reinterpret_cast<Conversation*>(conversation_pointer);
  auto cloned_conversation = conversation->Clone();
  if (!cloned_conversation.ok()) {
    ThrowLiteRtLmJniException(
        env, cloned_conversation.status(),
        absl::StrCat("Failed to clone conversation: ",
                     cloned_conversation.status().ToString()));
    return 0;
  }
  return reinterpret_cast<jlong>(cloned_conversation->release());
}

LITERTLM_JNIEXPORT void JNICALL JNI_METHOD(nativeSendMessageAsync)(
    JNIEnv* env, jclass thiz, jlong conversation_pointer,
    jstring messageJSONString, jstring extraContextJsonString, jobject callback,
    jobject visual_token_budget, jobject repetition_penalty_config_obj,
    jobject no_repeat_ngram_config_obj, jintArray suppress_tokens_array,
    jint max_output_token, jobject thinking_config_obj, jint constraint_type,
    jstring constraint_string, jint tool_choice_type,
    jobjectArray tool_choice_names) {
  JavaVM* jvm = nullptr;
  if (env->GetJavaVM(&jvm) != JNI_OK) {
    ThrowLiteRtLmJniException(env, absl::StatusCode::kInternal,
                              "Failed to get JavaVM");
    return;
  }

  Conversation* conversation =
      reinterpret_cast<Conversation*>(conversation_pointer);

  const char* json_chars = env->GetStringUTFChars(messageJSONString, nullptr);
  litert::lm::Message json_message = nlohmann::ordered_json::parse(json_chars);
  env->ReleaseStringUTFChars(messageJSONString, json_chars);

  litert::lm::OptionalArgs optional_args;
  nlohmann::ordered_json extra_context =
      GetExtraContextJson(env, extraContextJsonString);
  if (!extra_context.is_null() && !extra_context.empty()) {
    optional_args.extra_context = extra_context;
  }

  auto args = GetDataProcessorArguments(env, conversation, visual_token_budget);
  if (args.has_value()) {
    optional_args.args = std::move(args);
  }

  if (repetition_penalty_config_obj != nullptr) {
    optional_args.repetition_penalty_config =
        CreateRepetitionPenaltyConfigFromJni(env,
                                             repetition_penalty_config_obj);
  }

  if (no_repeat_ngram_config_obj != nullptr) {
    optional_args.no_repeat_ngram_config =
        CreateNoRepeatNgramConfigFromJni(env, no_repeat_ngram_config_obj);
  }

  if (suppress_tokens_array != nullptr) {
    optional_args.suppress_tokens_config =
        CreateSuppressTokensConfigFromJni(env, suppress_tokens_array);
  }

  if (max_output_token > 0) {
    optional_args.max_output_tokens = max_output_token;
  }

  if (thinking_config_obj != nullptr) {
    optional_args.thinking_config =
        CreateThinkingConfigFromJni(env, thinking_config_obj);
  }

  if (constraint_type != 0) {
    litert::lm::LlGuidanceConstraintArg constraint_arg;
    if (constraint_type == 1) {
      constraint_arg.constraint_type = litert::lm::LlgConstraintType::kRegex;
    } else if (constraint_type == 2) {
      constraint_arg.constraint_type =
          litert::lm::LlgConstraintType::kJsonSchema;
    }
    if (constraint_string != nullptr) {
      const char* constraint_chars =
          env->GetStringUTFChars(constraint_string, nullptr);
      constraint_arg.constraint_string = constraint_chars;
      env->ReleaseStringUTFChars(constraint_string, constraint_chars);
    }
    optional_args.decoding_constraint = constraint_arg;
  }

  auto tool_choice =
      CreateToolChoiceFromJni(env, tool_choice_type, tool_choice_names);
  if (!tool_choice.ok()) {
    ThrowLiteRtLmJniException(
        env, tool_choice.status(),
        absl::StrCat("Failed to start nativeSendMessageAsync: ",
                     tool_choice.status().ToString()));
    return;
  }
  optional_args.tool_choice = *std::move(tool_choice);

  jobject callback_global = env->NewGlobalRef(callback);
  jclass callback_class = env->GetObjectClass(callback_global);
  if (callback_class == nullptr) {
    env->DeleteGlobalRef(callback_global);
    ThrowLiteRtLmJniException(env, absl::StatusCode::kInternal,
                              "Failed to get callback class");
    return;
  }
  jmethodID on_message_mid =
      env->GetMethodID(callback_class, "onMessage", "(Ljava/lang/String;)V");
  jmethodID on_complete_mid =
      env->GetMethodID(callback_class, "onDone", "(Ljava/lang/String;)V");
  jmethodID on_error_mid =
      env->GetMethodID(callback_class, "onError", "(ILjava/lang/String;)V");
  env->DeleteLocalRef(callback_class);

  if (on_message_mid == nullptr || on_complete_mid == nullptr ||
      on_error_mid == nullptr) {
    env->DeleteGlobalRef(callback_global);
    ThrowLiteRtLmJniException(env, absl::StatusCode::kInternal,
                              "Failed to get callback method IDs");
    return;
  }

  auto terminal_reached = std::make_shared<bool>(false);

  absl::AnyInvocable<void(absl::StatusOr<Message>)> callback_fn =
      [jvm, callback_global, on_message_mid, on_complete_mid, on_error_mid,
       terminal_reached](absl::StatusOr<Message> message) {
        if (*terminal_reached) return;
        bool attached = false;
        JNIEnv* env = GetJniEnvAndAttach(jvm, &attached);
        if (!env) return;

        // This lambda is to clean up the global reference.
        auto on_done_fn = [jvm, callback_global, terminal_reached]() {
          if (*terminal_reached) return;
          *terminal_reached = true;
          bool attached = false;
          JNIEnv* env = GetJniEnvAndAttach(jvm, &attached);
          if (env) {
            env->DeleteGlobalRef(callback_global);
            if (attached && jvm->DetachCurrentThread() != JNI_OK) {
              ABSL_LOG(ERROR) << "Failed to detach from JVM in on_done_fn.";
            }
          }
        };

        if (message.ok()) {
          if (litert::lm::IsEndOfTurnMessage(*message)) {
            // A null message (the legacy end-of-turn marker) is passed as null.
            ScopedLocalRef<jstring> end_of_turn_jstr(
                env, message->is_null()
                         ? nullptr
                         : NewStringStandardUTF(env, message->dump()));
            env->CallVoidMethod(callback_global, on_complete_mid,
                                end_of_turn_jstr.get());
            on_done_fn();
          } else {
            std::string message_str = message->dump();
            jstring message_jstr = NewStringStandardUTF(env, message_str);
            env->CallVoidMethod(callback_global, on_message_mid, message_jstr);
            env->DeleteLocalRef(message_jstr);
          }
        } else {
          ABSL_LOG(WARNING) << "Receive callback OnError: " << message.status();
          jstring err_message =
              NewStringStandardUTF(env, message.status().message().data());
          env->CallVoidMethod(callback_global, on_error_mid,
                              (jint)message.status().code(), err_message);
          env->DeleteLocalRef(err_message);
          on_done_fn();
        }

        if (attached && jvm->DetachCurrentThread() != JNI_OK) {
          ABSL_LOG(ERROR) << "Failed to detach from JVM in callback_fn.";
        }
      };

  auto status = conversation->SendMessageAsync(
      json_message, std::move(callback_fn), std::move(optional_args));

  if (!status.ok()) {
    ThrowLiteRtLmJniException(
        env, status,
        "Failed to start nativeSendMessageAsync: " + status.ToString());
  }
}

LITERTLM_JNIEXPORT jstring JNICALL JNI_METHOD(nativeSendMessage)(
    JNIEnv* env, jclass thiz, jlong conversation_pointer,
    jstring messageJSONString, jstring extraContextJsonString,
    jobject visual_token_budget, jobject repetition_penalty_config_obj,
    jobject no_repeat_ngram_config_obj, jintArray suppress_tokens_array,
    jint max_output_token, jobject thinking_config_obj, jint constraint_type,
    jstring constraint_string, jint tool_choice_type,
    jobjectArray tool_choice_names) {
  Conversation* conversation =
      reinterpret_cast<Conversation*>(conversation_pointer);

  const char* json_chars = env->GetStringUTFChars(messageJSONString, nullptr);
  litert::lm::Message json_message = nlohmann::ordered_json::parse(json_chars);
  env->ReleaseStringUTFChars(messageJSONString, json_chars);

  litert::lm::OptionalArgs optional_args;
  nlohmann::ordered_json extra_context =
      GetExtraContextJson(env, extraContextJsonString);
  if (!extra_context.is_null() && !extra_context.empty()) {
    optional_args.extra_context = extra_context;
  }

  auto args = GetDataProcessorArguments(env, conversation, visual_token_budget);
  if (args.has_value()) {
    optional_args.args = std::move(args);
  }

  if (repetition_penalty_config_obj != nullptr) {
    optional_args.repetition_penalty_config =
        CreateRepetitionPenaltyConfigFromJni(env,
                                             repetition_penalty_config_obj);
  }

  if (no_repeat_ngram_config_obj != nullptr) {
    optional_args.no_repeat_ngram_config =
        CreateNoRepeatNgramConfigFromJni(env, no_repeat_ngram_config_obj);
  }

  if (suppress_tokens_array != nullptr) {
    optional_args.suppress_tokens_config =
        CreateSuppressTokensConfigFromJni(env, suppress_tokens_array);
  }

  if (max_output_token > 0) {
    optional_args.max_output_tokens = max_output_token;
  }

  if (thinking_config_obj != nullptr) {
    optional_args.thinking_config =
        CreateThinkingConfigFromJni(env, thinking_config_obj);
  }

  if (constraint_type != 0) {
    litert::lm::LlGuidanceConstraintArg constraint_arg;
    if (constraint_type == 1) {
      constraint_arg.constraint_type = litert::lm::LlgConstraintType::kRegex;
    } else if (constraint_type == 2) {
      constraint_arg.constraint_type =
          litert::lm::LlgConstraintType::kJsonSchema;
    }
    if (constraint_string != nullptr) {
      const char* constraint_chars =
          env->GetStringUTFChars(constraint_string, nullptr);
      constraint_arg.constraint_string = constraint_chars;
      env->ReleaseStringUTFChars(constraint_string, constraint_chars);
    }
    optional_args.decoding_constraint = constraint_arg;
  }

  auto tool_choice =
      CreateToolChoiceFromJni(env, tool_choice_type, tool_choice_names);
  if (!tool_choice.ok()) {
    ThrowLiteRtLmJniException(env, tool_choice.status(),
                              absl::StrCat("Failed to call nativeSendMessage: ",
                                           tool_choice.status().ToString()));
    return nullptr;
  }
  optional_args.tool_choice = *std::move(tool_choice);

  auto response =
      conversation->SendMessage(json_message, std::move(optional_args));
  if (!response.ok()) {
    ThrowLiteRtLmJniException(
        env, response.status(),
        "Failed to call nativeSendMessage: " + response.status().ToString());
    return nullptr;
  }

  return NewStringStandardUTF(env, response->dump());
}

LITERTLM_JNIEXPORT void JNICALL JNI_METHOD(nativeConversationCancelProcess)(
    JNIEnv* env, jclass thiz, jlong conversation_pointer) {
  Conversation* conversation =
      reinterpret_cast<Conversation*>(conversation_pointer);
  conversation->CancelProcess();
}

LITERTLM_JNIEXPORT jstring JNICALL JNI_METHOD(
    nativeConversationRenderMessageIntoString)(JNIEnv* env, jclass thiz,
                                               jlong conversation_pointer,
                                               jstring messageJSONString,
                                               jstring extraContextJsonString) {
  Conversation* conversation =
      reinterpret_cast<Conversation*>(conversation_pointer);

  const char* json_chars = env->GetStringUTFChars(messageJSONString, nullptr);
  litert::lm::Message json_message = nlohmann::ordered_json::parse(json_chars);
  env->ReleaseStringUTFChars(messageJSONString, json_chars);

  litert::lm::OptionalArgs optional_args;
  nlohmann::ordered_json extra_context =
      GetExtraContextJson(env, extraContextJsonString);
  if (!extra_context.is_null() && !extra_context.empty()) {
    optional_args.extra_context = extra_context;
  }

  auto response = conversation->RenderMessageIntoString(
      json_message, std::move(optional_args));
  if (!response.ok()) {
    ThrowLiteRtLmJniException(
        env, response.status(),
        "Failed to call nativeConversationRenderMessageIntoString: " +
            response.status().ToString());
    return nullptr;
  }

  return NewStringStandardUTF(env, *response);
}

LITERTLM_JNIEXPORT jstring JNICALL JNI_METHOD(
    nativeConversationRenderPrefaceIntoString)(JNIEnv* env, jclass thiz,
                                               jlong conversation_pointer) {
  Conversation* conversation =
      reinterpret_cast<Conversation*>(conversation_pointer);

  auto response =
      conversation->RenderPrefaceIntoString(litert::lm::OptionalArgs());
  if (!response.ok()) {
    ThrowLiteRtLmJniException(
        env, response.status(),
        absl::StrCat(
            "Failed to call nativeConversationRenderPrefaceIntoString: ",
            response.status().ToString()));
    return nullptr;
  }

  return NewStringStandardUTF(env, *response);
}

LITERTLM_JNIEXPORT jlong JNICALL JNI_METHOD(nativeCreateModelInfo)(
    JNIEnv* env, jclass thiz, jstring model_path) {
  const char* model_path_chars = env->GetStringUTFChars(model_path, nullptr);
  std::string model_path_str(model_path_chars);
  env->ReleaseStringUTFChars(model_path, model_path_chars);

  LiteRtLmLoadedFile* model_info = nullptr;
  LiteRtLmStatusCode status =
      litert_lm_loaded_file_create(model_path_str.c_str(), &model_info);
  if (status != kLiteRtLmStatusOk) {
    // The C API status codes match absl::StatusCode.
    ThrowLiteRtLmJniException(
        env, static_cast<absl::StatusCode>(status),
        "Failed to open LiteRT-LM file: " + model_path_str);
    return 0;
  }

  return reinterpret_cast<jlong>(model_info);
}

LITERTLM_JNIEXPORT void JNICALL JNI_METHOD(nativeDeleteModelInfo)(
    JNIEnv* env, jclass thiz, jlong model_info_pointer) {
  litert_lm_loaded_file_delete(
      reinterpret_cast<LiteRtLmLoadedFile*>(model_info_pointer));
}

// JNI bridge method to check speculative decoding support.
LITERTLM_JNIEXPORT jboolean JNICALL
JNI_METHOD(nativeHasSpeculativeDecodingSupport)(JNIEnv* env, jclass thiz,
                                                jlong model_info_pointer) {
  return GetModelInfoValue(false, [&](bool* out) {
    return litert_lm_loaded_file_has_speculative_decoding_support(
        reinterpret_cast<LiteRtLmLoadedFile*>(model_info_pointer), out);
  });
}

// JNI bridge method to check thinking/reasoning budget support.
LITERTLM_JNIEXPORT jboolean JNICALL JNI_METHOD(nativeSupportsThinking)(
    JNIEnv* env, jclass thiz, jlong model_info_pointer) {
  return GetModelInfoValue(false, [&](bool* out) {
    return litert_lm_loaded_file_supports_thinking(
        reinterpret_cast<LiteRtLmLoadedFile*>(model_info_pointer), out);
  });
}

// JNI bridge method to check function calling/tool use support.
LITERTLM_JNIEXPORT jboolean JNICALL JNI_METHOD(nativeSupportsFunctionCalling)(
    JNIEnv* env, jclass thiz, jlong model_info_pointer) {
  return GetModelInfoValue(false, [&](bool* out) {
    return litert_lm_loaded_file_supports_function_calling(
        reinterpret_cast<LiteRtLmLoadedFile*>(model_info_pointer), out);
  });
}

LITERTLM_JNIEXPORT jint JNICALL JNI_METHOD(nativeSamplerType)(
    JNIEnv* env, jclass thiz, jlong model_info_pointer) {
  return GetModelInfoValue(
      kLiteRtLmSamplerTypeUnspecified, [&](LiteRtLmSamplerType* out) {
        return litert_lm_loaded_file_sampler_type(
            reinterpret_cast<LiteRtLmLoadedFile*>(model_info_pointer), out);
      });
}

LITERTLM_JNIEXPORT jfloat JNICALL JNI_METHOD(nativeSamplerTemp)(
    JNIEnv* env, jclass thiz, jlong model_info_pointer) {
  return GetModelInfoValue(0.0f, [&](float* out) {
    return litert_lm_loaded_file_sampler_temperature(
        reinterpret_cast<LiteRtLmLoadedFile*>(model_info_pointer), out);
  });
}

LITERTLM_JNIEXPORT jint JNICALL JNI_METHOD(nativeSamplerTopK)(
    JNIEnv* env, jclass thiz, jlong model_info_pointer) {
  return GetModelInfoValue(int32_t{0}, [&](int32_t* out) {
    return litert_lm_loaded_file_sampler_top_k(
        reinterpret_cast<LiteRtLmLoadedFile*>(model_info_pointer), out);
  });
}

LITERTLM_JNIEXPORT jfloat JNICALL JNI_METHOD(nativeSamplerTopP)(
    JNIEnv* env, jclass thiz, jlong model_info_pointer) {
  return GetModelInfoValue(0.0f, [&](float* out) {
    return litert_lm_loaded_file_sampler_top_p(
        reinterpret_cast<LiteRtLmLoadedFile*>(model_info_pointer), out);
  });
}

// JNI bridge method to check if the model supports the requested input
// modality.
LITERTLM_JNIEXPORT jboolean JNICALL JNI_METHOD(nativeSupportsInputModality)(
    JNIEnv* env, jclass thiz, jlong model_info_pointer, jint modality) {
  return GetModelInfoValue(false, [&](bool* out) {
    return litert_lm_loaded_file_supports_input_modality(
        reinterpret_cast<LiteRtLmLoadedFile*>(model_info_pointer),
        static_cast<LiteRtLmModality>(modality), out);
  });
}

LITERTLM_JNIEXPORT jint JNICALL JNI_METHOD(nativeMaxVisionTokenBudget)(
    JNIEnv* env, jclass thiz, jlong model_info_pointer) {
  return GetModelInfoValue(int32_t{-1}, [&](int32_t* out) {
    return litert_lm_loaded_file_max_vision_token_budget(
        reinterpret_cast<LiteRtLmLoadedFile*>(model_info_pointer), out);
  });
}

LITERTLM_JNIEXPORT jint JNICALL JNI_METHOD(nativeMaxContextTokens)(
    JNIEnv* env, jclass thiz, jlong model_info_pointer) {
  return GetModelInfoValue(uint32_t{0}, [&](uint32_t* out) {
    return litert_lm_loaded_file_max_context_tokens(
        reinterpret_cast<LiteRtLmLoadedFile*>(model_info_pointer), out);
  });
}

LITERTLM_JNIEXPORT jboolean JNICALL JNI_METHOD(nativeIsDynamicContext)(
    JNIEnv* env, jclass thiz, jlong model_info_pointer) {
  return GetModelInfoValue(false, [&](bool* out) {
    return litert_lm_loaded_file_is_dynamic_context(
        reinterpret_cast<LiteRtLmLoadedFile*>(model_info_pointer), out);
  });
}

LITERTLM_JNIEXPORT jintArray JNICALL JNI_METHOD(nativeVisionSignatureSelection)(
    JNIEnv* env, jclass thiz, jlong model_info_pointer) {
  return GetModelInfoIntArray(
      env, reinterpret_cast<LiteRtLmLoadedFile*>(model_info_pointer),
      litert_lm_loaded_file_vision_signature_selection);
}

LITERTLM_JNIEXPORT jstring JNICALL JNI_METHOD(nativeMinRuntimeVersion)(
    JNIEnv* env, jclass thiz, jlong model_info_pointer) {
  const char* version = GetModelInfoValue(
      static_cast<const char*>(nullptr), [&](const char** out) {
        return litert_lm_loaded_file_min_runtime_version(
            reinterpret_cast<LiteRtLmLoadedFile*>(model_info_pointer), out);
      });
  if (version == nullptr) {
    return nullptr;
  }
  return env->NewStringUTF(version);
}

LITERTLM_JNIEXPORT jintArray JNICALL JNI_METHOD(
    nativeModalitySupportedBackends)(JNIEnv* env, jclass thiz,
                                     jlong model_info_pointer, jint modality) {
  auto* model_info = reinterpret_cast<LiteRtLmLoadedFile*>(model_info_pointer);
  const auto c_modality = static_cast<LiteRtLmModality>(modality);
  size_t count = GetModelInfoValue(size_t{0}, [&](size_t* out) {
    return litert_lm_loaded_file_modality_supported_backends(
        model_info, c_modality, nullptr, 0, out);
  });
  if (count == 0) {
    return nullptr;
  }
  std::vector<LiteRtLmBackendType> backends(count);
  size_t written = GetModelInfoValue(size_t{0}, [&](size_t* out) {
    return litert_lm_loaded_file_modality_supported_backends(
        model_info, c_modality, backends.data(), count, out);
  });
  count = std::min(count, written);
  if (count == 0) {
    return nullptr;
  }
  const jsize size = static_cast<jsize>(count);
  jintArray result = env->NewIntArray(size);
  if (result == nullptr) return nullptr;
  std::vector<jint> j_backends(count);
  for (size_t i = 0; i < count; ++i) {
    j_backends[i] = static_cast<jint>(backends[i]);
  }
  env->SetIntArrayRegion(result, 0, size, j_backends.data());
  return result;
}

LITERTLM_JNIEXPORT jint JNICALL JNI_METHOD(nativeModalityNpuBrand)(
    JNIEnv* env, jclass thiz, jlong model_info_pointer, jint modality) {
  return static_cast<jint>(
      GetModelInfoValue(kLiteRtLmNpuBrandUnknown, [&](LiteRtLmNpuBrand* out) {
        return litert_lm_loaded_file_modality_npu_brand(
            reinterpret_cast<LiteRtLmLoadedFile*>(model_info_pointer),
            static_cast<LiteRtLmModality>(modality), out);
      }));
}

// JNI bridge method to get the NPU SoC name string for a given modality.
LITERTLM_JNIEXPORT jstring JNICALL JNI_METHOD(nativeModalitySocName)(
    JNIEnv* env, jclass thiz, jlong model_info_pointer, jint modality) {
  const char* soc_name = GetModelInfoValue(
      static_cast<const char*>(nullptr), [&](const char** out) {
        return litert_lm_loaded_file_modality_soc_name(
            reinterpret_cast<LiteRtLmLoadedFile*>(model_info_pointer),
            static_cast<LiteRtLmModality>(modality), out);
      });
  if (soc_name == nullptr) {
    return nullptr;
  }
  return env->NewStringUTF(soc_name);
}

LITERTLM_JNIEXPORT jint JNICALL JNI_METHOD(nativeModelType)(
    JNIEnv* env, jclass thiz, jlong model_info_pointer) {
  return static_cast<jint>(
      GetModelInfoValue(kLiteRtLmModelTypeUnknown, [&](LiteRtLmModelType* out) {
        return litert_lm_loaded_file_model_type(
            reinterpret_cast<LiteRtLmLoadedFile*>(model_info_pointer), out);
      }));
}

LITERTLM_JNIEXPORT jint JNICALL JNI_METHOD(nativeEmbeddingDimension)(
    JNIEnv* env, jclass thiz, jlong model_info_pointer) {
  return GetModelInfoValue(int32_t{-1}, [&](int32_t* out) {
    return litert_lm_loaded_file_embedding_dimension(
        reinterpret_cast<LiteRtLmLoadedFile*>(model_info_pointer), out);
  });
}

LITERTLM_JNIEXPORT jintArray JNICALL
JNI_METHOD(nativeEmbeddingSignatureSelection)(JNIEnv* env, jclass thiz,
                                              jlong model_info_pointer) {
  return GetModelInfoIntArray(
      env, reinterpret_cast<LiteRtLmLoadedFile*>(model_info_pointer),
      litert_lm_loaded_file_embedding_signature_selection);
}

LITERTLM_JNIEXPORT jlong JNICALL JNI_METHOD(nativeCreateEmbeddingEngine)(
    JNIEnv* env, jclass thiz, jint model_fd, jstring model_path,
    jstring backend, jstring vision_backend, jstring audio_backend,
    jstring cache_dir, jstring main_npu_native_library_dir,
    jstring vision_npu_native_library_dir, jstring audio_npu_native_library_dir,
    jint main_backend_num_threads, jint audio_backend_num_threads,
    jint max_input_length, jint vision_tokens_per_image,
    jint activation_data_type, jobject min_vision_tokens_per_image) {
  ::litert::ScopedFile scoped_file;
  absl::StatusOr<litert::lm::ModelAssets> model_assets;

  if (model_fd >= 0) {
#if defined(_WIN32)
    ThrowLiteRtLmJniException(
        env, absl::StatusCode::kUnimplemented,
        "Model file descriptor is not supported on Windows.");
    return 0;
#else
    auto owned_fd = dup(model_fd);
    if (owned_fd < 0) {
      ThrowLiteRtLmJniException(
          env, absl::StatusCode::kInternal,
          absl::StrCat("Failed to duplicate input file descriptor: ",
                       strerror(errno)));
      return 0;
    }
    scoped_file = ::litert::ScopedFile(owned_fd);
    auto dup_status = scoped_file.Duplicate();
    if (!dup_status.ok()) {
      ThrowLiteRtLmJniException(
          env, dup_status.status(),
          absl::StrCat("Failed to duplicate model file descriptor: ",
                       dup_status.status().ToString()));
      return 0;
    }
    auto shared_scoped_file =
        std::make_shared<::litert::ScopedFile>(std::move(*dup_status));
    model_assets = litert::lm::ModelAssets::Create(shared_scoped_file);
#endif
  } else {
    std::string model_path_str;
    if (model_path != nullptr) {
      const char* model_path_chars =
          env->GetStringUTFChars(model_path, nullptr);
      model_path_str = model_path_chars;
      env->ReleaseStringUTFChars(model_path, model_path_chars);
    }

    auto open_status = ::litert::ScopedFile::Open(model_path_str);
    if (!open_status.ok()) {
      ThrowLiteRtLmJniException(env, open_status.status(),
                                absl::StrCat("Failed to open model file: ",
                                             open_status.status().ToString()));
      return 0;
    }
    scoped_file = std::move(*open_status);
    model_assets = litert::lm::ModelAssets::Create(model_path_str);
  }

  if (!model_assets.ok()) {
    ThrowLiteRtLmJniException(env, model_assets.status(),
                              absl::StrCat("Failed to create model assets: ",
                                           model_assets.status().ToString()));
    return 0;
  }

  auto loader = litert::lm::LitertLmLoader::Create(std::move(scoped_file));
  if (!loader.ok()) {
    ThrowLiteRtLmJniException(
        env, loader.status(),
        absl::StrCat("Failed to create loader: ", loader.status().ToString()));
    return 0;
  }

  auto resources =
      litert::lm::ModelResourcesLitertLm::Create(std::move(*loader));
  if (!resources.ok()) {
    ThrowLiteRtLmJniException(env, resources.status(),
                              absl::StrCat("Failed to create model resources: ",
                                           resources.status().ToString()));
    return 0;
  }

  auto tokenizer = (*resources)->GetTokenizer();
  if (!tokenizer.ok() || !*tokenizer) {
    // A failed lookup keeps its native status code and message; only a lookup
    // that succeeds without a tokenizer is NOT_FOUND.
    if (!tokenizer.ok()) {
      ThrowLiteRtLmJniException(
          env, tokenizer.status(),
          absl::StrCat("Tokenizer not found in model resources: ",
                       tokenizer.status().ToString()));
    } else {
      ThrowLiteRtLmJniException(env, absl::StatusCode::kNotFound,
                                "Tokenizer not found in model resources.");
    }
    return 0;
  }

  const char* backend_chars = env->GetStringUTFChars(backend, nullptr);
  std::string backend_str(backend_chars);
  env->ReleaseStringUTFChars(backend, backend_chars);

  // An empty main backend lets the engine choose its default.
  absl::StatusOr<litert::lm::Backend> backend_enum =
      backend_str.empty() ? litert::lm::Backend::UNSPECIFIED
                          : litert::lm::GetBackendFromString(backend_str);
  if (!backend_enum.ok()) {
    ThrowLiteRtLmJniException(env, backend_enum.status(),
                              backend_enum.status().ToString());
    return 0;
  }

  const char* vision_backend_chars =
      env->GetStringUTFChars(vision_backend, nullptr);
  std::string vision_backend_str(vision_backend_chars);
  env->ReleaseStringUTFChars(vision_backend, vision_backend_chars);

  std::optional<litert::lm::Backend> vision_backend_optional = std::nullopt;
  if (!vision_backend_str.empty()) {
    auto vision_backend_enum =
        litert::lm::GetBackendFromString(vision_backend_str);
    if (!vision_backend_enum.ok()) {
      ThrowLiteRtLmJniException(env, vision_backend_enum.status(),
                                vision_backend_enum.status().ToString());
      return 0;
    }
    vision_backend_optional = vision_backend_enum.value();
  }

  const char* audio_backend_chars =
      env->GetStringUTFChars(audio_backend, nullptr);
  std::string audio_backend_str(audio_backend_chars);
  env->ReleaseStringUTFChars(audio_backend, audio_backend_chars);

  std::optional<litert::lm::Backend> audio_backend_optional = std::nullopt;
  if (!audio_backend_str.empty()) {
    auto audio_backend_enum =
        litert::lm::GetBackendFromString(audio_backend_str);
    if (!audio_backend_enum.ok()) {
      ThrowLiteRtLmJniException(env, audio_backend_enum.status(),
                                audio_backend_enum.status().ToString());
      return 0;
    }
    audio_backend_optional = audio_backend_enum.value();
  }

  auto settings = litert::lm::EmbeddingEngineSettings::CreateDefault(
      *model_assets, *backend_enum, vision_backend_optional,
      audio_backend_optional);
  if (!settings.ok()) {
    ThrowLiteRtLmJniException(env, settings.status(),
                              "Failed to create embedding engine settings: " +
                                  settings.status().ToString());
    return 0;
  }

  const char* cache_dir_chars = env->GetStringUTFChars(cache_dir, nullptr);
  std::string cache_dir_str(cache_dir_chars);
  env->ReleaseStringUTFChars(cache_dir, cache_dir_chars);
  if (!cache_dir_str.empty()) {
    settings->GetMutableMainExecutorSettings().SetCacheDir(cache_dir_str);
    if (vision_backend_optional.has_value() &&
        settings->GetVisionExecutorSettings().has_value()) {
      settings->GetMutableVisionExecutorSettings()->SetCacheDir(cache_dir_str);
    }
    if (audio_backend_optional.has_value() &&
        settings->GetAudioExecutorSettings().has_value()) {
      settings->GetMutableAudioExecutorSettings()->SetCacheDir(cache_dir_str);
    }
  }

  const char* main_npu_native_library_dir_chars =
      env->GetStringUTFChars(main_npu_native_library_dir, nullptr);
  std::string main_npu_native_library_dir_str(
      main_npu_native_library_dir_chars);
  env->ReleaseStringUTFChars(main_npu_native_library_dir,
                             main_npu_native_library_dir_chars);
  if (!main_npu_native_library_dir_str.empty()) {
    settings->GetMutableMainExecutorSettings().SetLitertDispatchLibDir(
        main_npu_native_library_dir_str);
  }

  const char* vision_npu_native_library_dir_chars =
      env->GetStringUTFChars(vision_npu_native_library_dir, nullptr);
  std::string vision_npu_native_library_dir_str(
      vision_npu_native_library_dir_chars);
  env->ReleaseStringUTFChars(vision_npu_native_library_dir,
                             vision_npu_native_library_dir_chars);
  if (!vision_npu_native_library_dir_str.empty() &&
      vision_backend_optional.has_value() &&
      settings->GetVisionExecutorSettings().has_value()) {
    settings->GetMutableVisionExecutorSettings()->SetLitertDispatchLibDir(
        vision_npu_native_library_dir_str);
  }

  const char* audio_npu_native_library_dir_chars =
      env->GetStringUTFChars(audio_npu_native_library_dir, nullptr);
  std::string audio_npu_native_library_dir_str(
      audio_npu_native_library_dir_chars);
  env->ReleaseStringUTFChars(audio_npu_native_library_dir,
                             audio_npu_native_library_dir_chars);
  if (!audio_npu_native_library_dir_str.empty() &&
      audio_backend_optional.has_value() &&
      settings->GetAudioExecutorSettings().has_value()) {
    settings->GetMutableAudioExecutorSettings()->SetLitertDispatchLibDir(
        audio_npu_native_library_dir_str);
  }

  if (main_backend_num_threads > 0) {
    settings->GetMutableMainExecutorSettings().SetNumThreads(
        main_backend_num_threads);
  }

  if (audio_backend_optional.has_value() && audio_backend_num_threads > 0 &&
      settings->GetAudioExecutorSettings().has_value()) {
    settings->GetMutableAudioExecutorSettings()->SetNumThreads(
        audio_backend_num_threads);
  }

  if (max_input_length > 0) {
    settings->SetMaxInputLength(max_input_length);
  }
  if (vision_tokens_per_image > 0) {
    settings->SetVisionTokensPerImage(vision_tokens_per_image);
  }
  if (std::optional<int> opt_min_vision_tokens =
          GetOptionalInt(env, min_vision_tokens_per_image);
      opt_min_vision_tokens.has_value()) {
    settings->SetMinVisionTokensPerImage(*opt_min_vision_tokens);
  }

  if (activation_data_type >= 0) {
    auto data_type = ConvertActivationDataType(activation_data_type);
    if (!data_type.ok()) {
      ThrowLiteRtLmJniException(env, data_type.status(),
                                data_type.status().ToString());
      return 0;
    }
    settings->GetMutableMainExecutorSettings().SetActivationDataType(
        *data_type);
    if (settings->GetMutableVisionExecutorSettings().has_value()) {
      settings->GetMutableVisionExecutorSettings()->SetActivationDataType(
          *data_type);
    }
    if (settings->GetMutableAudioExecutorSettings().has_value()) {
      settings->GetMutableAudioExecutorSettings()->SetActivationDataType(
          *data_type);
    }
  }

  auto owned_env = litert::lm::CreateEnvironment(*settings, (*resources).get());
  if (!owned_env.ok()) {
    ThrowLiteRtLmJniException(
        env, owned_env.status(),
        "Failed to create environment: " + owned_env.status().ToString());
    return 0;
  }

  auto engine = litert::lm::EmbeddingEngineImpl::Create(
      std::move(*resources),
      std::make_unique<litert::lm::OwnedEnvironment>(std::move(*owned_env)),
      std::move(*tokenizer), std::move(*settings));
  if (!engine.ok()) {
    ThrowLiteRtLmJniException(
        env, engine.status(),
        "Failed to create EmbeddingEngineImpl: " + engine.status().ToString());
    return 0;
  }

  return reinterpret_cast<jlong>(engine->release());
}

LITERTLM_JNIEXPORT void JNICALL JNI_METHOD(nativeDeleteEmbeddingEngine)(
    JNIEnv* env, jclass thiz, jlong embedding_engine_pointer) {
  if (embedding_engine_pointer != 0) {
    delete reinterpret_cast<litert::lm::EmbeddingEngine*>(
        embedding_engine_pointer);
  }
}

LITERTLM_JNIEXPORT jobject JNICALL JNI_METHOD(nativeComputeEmbedding)(
    JNIEnv* env, jclass thiz, jlong embedding_engine_pointer,
    jobjectArray input_data, jobject normalize, jobject insert_special_tokens,
    jobject output_size, jobject vision_tokens_per_image) {
  auto* engine =
      reinterpret_cast<litert::lm::EmbeddingEngine*>(embedding_engine_pointer);
  if (!engine) {
    ThrowLiteRtLmJniException(env, absl::StatusCode::kFailedPrecondition,
                              "EmbeddingEngine pointer is null.");
    return nullptr;
  }

  std::vector<litert::lm::InputData> contents =
      GetNativeInputData(env, input_data);
  if (env->ExceptionCheck()) {
    return nullptr;
  }

  litert::lm::EmbeddingOptions options;
  if (auto opt_norm = GetOptionalBoolean(env, normalize);
      opt_norm.has_value()) {
    options.normalize = *opt_norm;
  }
  if (auto opt_tokens = GetOptionalBoolean(env, insert_special_tokens);
      opt_tokens.has_value()) {
    options.insert_special_tokens = *opt_tokens;
  }
  if (auto opt_size = GetOptionalInt(env, output_size); opt_size.has_value()) {
    options.output_size = *opt_size;
  }
  if (auto opt_vision_tokens = GetOptionalInt(env, vision_tokens_per_image);
      opt_vision_tokens.has_value()) {
    options.vision_tokens_per_image = *opt_vision_tokens;
  }

  auto response = engine->ComputeEmbedding(contents, options);
  if (!response.ok()) {
    ThrowLiteRtLmJniException(
        env, response.status(),
        "ComputeEmbedding failed: " + response.status().ToString());
    return nullptr;
  }

  auto vec = response->embedding;

  jclass response_cls =
      env->FindClass("com/google/ai/edge/litertlm/EmbeddingResponse");
  jmethodID ctor = env->GetMethodID(response_cls, "<init>", "([F)V");

  jfloatArray float_arr = env->NewFloatArray(vec.size());
  if (float_arr != nullptr && !vec.empty()) {
    env->SetFloatArrayRegion(float_arr, 0, vec.size(), vec.data());
  }

  jobject response_obj = env->NewObject(response_cls, ctor, float_arr);
  env->DeleteLocalRef(response_cls);
  env->DeleteLocalRef(float_arr);
  return response_obj;
}

LITERTLM_JNIEXPORT jobjectArray JNICALL JNI_METHOD(nativeComputeEmbeddingBatch)(
    JNIEnv* env, jclass thiz, jlong embedding_engine_pointer,
    jobjectArray input_data_batch, jobject normalize,
    jobject insert_special_tokens, jobject output_size,
    jobject vision_tokens_per_image) {
  auto* engine =
      reinterpret_cast<litert::lm::EmbeddingEngine*>(embedding_engine_pointer);
  if (!engine) {
    ThrowLiteRtLmJniException(env, absl::StatusCode::kFailedPrecondition,
                              "EmbeddingEngine pointer is null.");
    return nullptr;
  }

  jsize batch_size = env->GetArrayLength(input_data_batch);
  std::vector<std::vector<litert::lm::InputData>> contents_batch;
  contents_batch.reserve(batch_size);

  for (jsize i = 0; i < batch_size; ++i) {
    jobjectArray single_request = static_cast<jobjectArray>(
        env->GetObjectArrayElement(input_data_batch, i));
    contents_batch.push_back(GetNativeInputData(env, single_request));
    env->DeleteLocalRef(single_request);
    if (env->ExceptionCheck()) {
      return nullptr;
    }
  }

  litert::lm::EmbeddingOptions options;
  if (auto opt_norm = GetOptionalBoolean(env, normalize);
      opt_norm.has_value()) {
    options.normalize = *opt_norm;
  }
  if (auto opt_tokens = GetOptionalBoolean(env, insert_special_tokens);
      opt_tokens.has_value()) {
    options.insert_special_tokens = *opt_tokens;
  }
  if (auto opt_size = GetOptionalInt(env, output_size); opt_size.has_value()) {
    options.output_size = *opt_size;
  }
  if (auto opt_vision_tokens = GetOptionalInt(env, vision_tokens_per_image);
      opt_vision_tokens.has_value()) {
    options.vision_tokens_per_image = *opt_vision_tokens;
  }

  auto batch_response = engine->ComputeEmbeddingBatch(contents_batch, options);
  if (!batch_response.ok()) {
    ThrowLiteRtLmJniException(
        env, batch_response.status(),
        "ComputeEmbeddingBatch failed: " + batch_response.status().ToString());
    return nullptr;
  }

  jclass response_cls =
      env->FindClass("com/google/ai/edge/litertlm/EmbeddingResponse");
  jmethodID ctor = env->GetMethodID(response_cls, "<init>", "([F)V");

  jobjectArray result_array =
      env->NewObjectArray(batch_response->size(), response_cls, nullptr);

  for (size_t i = 0; i < batch_response->size(); ++i) {
    auto vec = (*batch_response)[i].embedding;

    jfloatArray float_arr = env->NewFloatArray(vec.size());
    if (float_arr != nullptr && !vec.empty()) {
      env->SetFloatArrayRegion(float_arr, 0, vec.size(), vec.data());
    }

    jobject response_obj = env->NewObject(response_cls, ctor, float_arr);
    env->SetObjectArrayElement(result_array, i, response_obj);
    env->DeleteLocalRef(response_obj);
    env->DeleteLocalRef(float_arr);
  }

  env->DeleteLocalRef(response_cls);
  return result_array;
}

LITERTLM_JNIEXPORT jboolean JNICALL JNI_METHOD(nativeModelSyncRangeWriterWrite)(
    JNIEnv* env, jclass thiz, jlong writer_pointer, jbyteArray data,
    jint offset, jint length) {
  auto* writer =
      reinterpret_cast<LiteRtLmModelSyncRangeWriter*>(writer_pointer);
  if (writer == nullptr || data == nullptr || offset < 0 || length < 0) {
    return JNI_FALSE;
  }
  if (length == 0) {
    return JNI_TRUE;
  }
  jsize array_len = env->GetArrayLength(data);
  if (offset > array_len || length > array_len - offset) {
    return JNI_FALSE;
  }
  constexpr jint kChunkSize = 16 * 1024;
  jbyte buffer[kChunkSize];
  jint remaining = length;
  jint current_offset = offset;
  while (remaining > 0) {
    const jint chunk = std::min(remaining, kChunkSize);
    env->GetByteArrayRegion(data, current_offset, chunk, buffer);
    if (env->ExceptionCheck()) {
      return JNI_FALSE;
    }
    if (litert_lm_model_sync_range_writer_write(
            writer, buffer, static_cast<size_t>(chunk)) != kLiteRtLmStatusOk) {
      return JNI_FALSE;
    }
    current_offset += chunk;
    remaining -= chunk;
  }
  return JNI_TRUE;
}

LITERTLM_JNIEXPORT void JNICALL JNI_METHOD(nativeModelSyncRangeWriterSetError)(
    JNIEnv* env, jclass thiz, jlong writer_pointer, jstring message) {
  auto* writer =
      reinterpret_cast<LiteRtLmModelSyncRangeWriter*>(writer_pointer);
  if (writer == nullptr) {
    return;
  }
  if (message == nullptr) {
    litert_lm_model_sync_range_writer_set_error(writer, nullptr);
    return;
  }
  std::string msg_str;
  if (!JStringToStandardUtf8(env, message, /*allow_nul=*/true, &msg_str)) {
    return;
  }
  litert_lm_model_sync_range_writer_set_error(writer, msg_str.c_str());
}

LITERTLM_JNIEXPORT jobject JNICALL JNI_METHOD(nativeCreateModelSyncPlan)(
    JNIEnv* env, jclass thiz, jstring local_model_path, jobject fetcher,
    jobject full_download_threshold) {
  std::string local_path_str;
  if (!JStringToStandardUtf8(env, local_model_path, /*allow_nul=*/false,
                             &local_path_str)) {
    return nullptr;
  }
  JniRangeFetcherContext ctx;
  LiteRtLmModelSyncOptions* options = nullptr;
  if (!PrepareModelSyncCall(env, fetcher, full_download_threshold, &ctx,
                            &options)) {
    return nullptr;
  }

  LiteRtLmModelSyncPlan* plan = nullptr;
  LiteRtLmStatusCode status = litert_lm_model_sync_plan_create_from_file(
      local_path_str.c_str(), &JniRangeFetcherTrampoline, &ctx, options, &plan);
  litert_lm_model_sync_options_delete(options);
  if (RethrowPendingFetcherException(env, ctx)) {
    litert_lm_model_sync_plan_delete(plan);
    return nullptr;
  }
  if (status != kLiteRtLmStatusOk || plan == nullptr) {
    ThrowModelSyncCError(env, status, "Failed to create model sync plan: ");
    return nullptr;
  }

  bool is_up_to_date = false;
  uint64_t bytes_to_download = 0;
  uint64_t bytes_to_reuse = 0;
  uint64_t total_remote_size = 0;
  const char* formatted = nullptr;
  // Reads the plan's fields until one fails, and keeps the status of the
  // failing read, so that the error carries its code instead of INTERNAL.
  LiteRtLmStatusCode read_status =
      litert_lm_model_sync_plan_is_up_to_date(plan, &is_up_to_date);
  if (read_status == kLiteRtLmStatusOk) {
    read_status = litert_lm_model_sync_plan_get_bytes_to_download(
        plan, &bytes_to_download);
  }
  if (read_status == kLiteRtLmStatusOk) {
    read_status =
        litert_lm_model_sync_plan_get_bytes_to_reuse(plan, &bytes_to_reuse);
  }
  if (read_status == kLiteRtLmStatusOk) {
    read_status = litert_lm_model_sync_plan_get_total_remote_size(
        plan, &total_remote_size);
  }
  if (read_status == kLiteRtLmStatusOk) {
    read_status = litert_lm_model_sync_plan_format(plan, &formatted);
  }
  const bool ok = read_status == kLiteRtLmStatusOk;
  std::string formatted_str =
      (ok && formatted != nullptr) ? std::string(formatted) : "";
  litert_lm_model_sync_plan_delete(plan);
  if (!ok) {
    ThrowModelSyncCError(env, read_status, "Failed to read model sync plan: ");
    return nullptr;
  }
  constexpr uint64_t kMaxJlong =
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
  if (bytes_to_download > kMaxJlong || bytes_to_reuse > kMaxJlong ||
      total_remote_size > kMaxJlong) {
    ThrowLiteRtLmJniException(
        env, absl::StatusCode::kOutOfRange,
        "ModelSync plan byte counts exceed signed 64-bit JNI bounds.");
    return nullptr;
  }

  ScopedLocalRef<jclass> plan_cls(
      env, env->FindClass("com/google/ai/edge/litertlm/SyncPlan"));
  if (plan_cls.get() == nullptr) {
    return nullptr;
  }
  jmethodID plan_ctor =
      env->GetMethodID(plan_cls.get(), "<init>", "(ZJJJLjava/lang/String;)V");
  if (plan_ctor == nullptr) {
    return nullptr;
  }
  ScopedLocalRef<jstring> j_formatted(env,
                                      NewStringStandardUTF(env, formatted_str));
  if (j_formatted.get() == nullptr) {
    return nullptr;
  }
  return env->NewObject(
      plan_cls.get(), plan_ctor, is_up_to_date ? JNI_TRUE : JNI_FALSE,
      static_cast<jlong>(bytes_to_download), static_cast<jlong>(bytes_to_reuse),
      static_cast<jlong>(total_remote_size), j_formatted.get());
}

LITERTLM_JNIEXPORT void JNICALL JNI_METHOD(nativeModelSyncUpdate)(
    JNIEnv* env, jclass thiz, jstring local_model_path,
    jstring output_model_path, jobject fetcher,
    jobject full_download_threshold) {
  std::string local_path_str;
  std::string output_path_str;
  if (!JStringToStandardUtf8(env, local_model_path, /*allow_nul=*/false,
                             &local_path_str) ||
      !JStringToStandardUtf8(env, output_model_path, /*allow_nul=*/false,
                             &output_path_str)) {
    return;
  }
  JniRangeFetcherContext ctx;
  LiteRtLmModelSyncOptions* options = nullptr;
  if (!PrepareModelSyncCall(env, fetcher, full_download_threshold, &ctx,
                            &options)) {
    return;
  }

  LiteRtLmStatusCode status = litert_lm_model_sync_update(
      local_path_str.c_str(), output_path_str.c_str(),
      &JniRangeFetcherTrampoline, &ctx, options);
  litert_lm_model_sync_options_delete(options);
  if (RethrowPendingFetcherException(env, ctx)) {
    return;
  }
  if (status != kLiteRtLmStatusOk) {
    ThrowModelSyncCError(env, status, "Failed to update model: ");
  }
}

LITERTLM_JNIEXPORT jstring JNICALL JNI_METHOD(nativeModelSyncCacheSync)(
    JNIEnv* env, jclass thiz, jstring cache_dir, jstring model_id,
    jobject fetcher, jobject full_download_threshold) {
  std::string cache_dir_str;
  std::string model_id_str;
  if (!JStringToStandardUtf8(env, cache_dir, /*allow_nul=*/false,
                             &cache_dir_str) ||
      !JStringToStandardUtf8(env, model_id, /*allow_nul=*/false,
                             &model_id_str)) {
    return nullptr;
  }
  JniRangeFetcherContext ctx;
  LiteRtLmModelSyncOptions* options = nullptr;
  if (!PrepareModelSyncCall(env, fetcher, full_download_threshold, &ctx,
                            &options)) {
    return nullptr;
  }

  LiteRtLmModelSyncResult* result = nullptr;
  LiteRtLmStatusCode status = litert_lm_model_sync_cache_sync(
      cache_dir_str.c_str(), model_id_str.c_str(), &JniRangeFetcherTrampoline,
      &ctx, options, &result);
  litert_lm_model_sync_options_delete(options);
  if (RethrowPendingFetcherException(env, ctx)) {
    litert_lm_model_sync_result_delete(result);
    return nullptr;
  }
  if (status != kLiteRtLmStatusOk || result == nullptr) {
    ThrowModelSyncCError(env, status, "Failed to sync cached model: ");
    return nullptr;
  }

  const char* cached_path = nullptr;
  status = litert_lm_model_sync_result_get_cached_path(result, &cached_path);
  jstring j_cached_path =
      (status == kLiteRtLmStatusOk && cached_path != nullptr)
          ? NewStringStandardUTF(env, cached_path)
          : nullptr;
  litert_lm_model_sync_result_delete(result);
  if (j_cached_path == nullptr && !env->ExceptionCheck()) {
    ThrowLiteRtLmJniException(env, absl::StatusCode::kInternal,
                              "Failed to retrieve cached model path.");
  }
  return j_cached_path;
}

}  // extern "C"
