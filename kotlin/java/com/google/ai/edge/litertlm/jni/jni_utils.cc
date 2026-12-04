/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "kotlin/java/com/google/ai/edge/litertlm/jni/jni_utils.h"

#include <jni.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "absl/log/absl_log.h"  // from @com_google_absl

namespace litert::lm::jni {

std::string JStringToString(JNIEnv* env, jstring jstr) {
  if (jstr == nullptr) return "";
  const char* chars = env->GetStringUTFChars(jstr, nullptr);
  if (chars == nullptr) return "";
  std::string result(chars);
  env->ReleaseStringUTFChars(jstr, chars);
  return result;
}

bool JStringToStandardUtf8(JNIEnv* env, jstring jstr, bool allow_nul,
                           std::string* out) {
  out->clear();
  if (jstr == nullptr) {
    return true;
  }
  const jsize len = env->GetStringLength(jstr);
  if (len <= 0) {
    return true;
  }
  const jchar* chars = env->GetStringChars(jstr, nullptr);
  if (chars == nullptr) {
    if (!env->ExceptionCheck()) {
      ScopedLocalRef<jclass> exc_cls(
          env, env->FindClass("java/lang/RuntimeException"));
      if (exc_cls.get() != nullptr) {
        env->ThrowNew(exc_cls.get(), "Failed to read JNI string characters.");
      }
    }
    return false;
  }

  std::string result;
  result.reserve(static_cast<size_t>(len));
  for (jsize i = 0; i < len; ++i) {
    uint32_t cp = chars[i];
    if (cp == 0 && !allow_nul) {
      env->ReleaseStringChars(jstr, chars);
      ScopedLocalRef<jclass> iae_cls(
          env, env->FindClass("java/lang/IllegalArgumentException"));
      if (iae_cls.get() != nullptr) {
        env->ThrowNew(iae_cls.get(),
                      "JNI string parameter must not contain NUL.");
      }
      return false;
    }
    if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < len && chars[i + 1] >= 0xDC00 &&
        chars[i + 1] <= 0xDFFF) {
      cp = 0x10000 + (((cp - 0xD800) << 10) | (chars[++i] - 0xDC00));
    } else if (cp >= 0xD800 && cp <= 0xDFFF) {
      cp = 0xFFFD;
    }
    if (cp <= 0x7F) {
      result.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
      result.push_back(static_cast<char>(0xC0 | (cp >> 6)));
      result.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
      result.push_back(static_cast<char>(0xE0 | (cp >> 12)));
      result.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      result.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
      result.push_back(static_cast<char>(0xF0 | (cp >> 18)));
      result.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
      result.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
      result.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
  }
  env->ReleaseStringChars(jstr, chars);
  *out = std::move(result);
  return true;
}

// Replacement of env->NewStringUTF(str.c_str()) to handle "Standard UTF-8".
//
// NewStringUTF() expects a "modified UTF-8" string. "Standard UTF-8" and
// "modified UTF-8" are mostly the same, but differ in the encoding of null
// characters and characters outside the Basic Multilingual Plane (BMP). Emojis
// often fall into this latter category. nlohmann::json::dump() also returns a
// "Standard UTF-8".
//
// https://developer.android.com/ndk/guides/jni-tips#utf-8-and-utf-16-strings
jstring NewStringStandardUTF(JNIEnv* env,
                             const std::string& standard_utf8_str) {
  // Create a jbyteArray from the UTF-8 string
  jbyteArray bytes = env->NewByteArray(standard_utf8_str.length());
  if (bytes == nullptr) return nullptr;
  env->SetByteArrayRegion(
      bytes, 0, standard_utf8_str.length(),
      reinterpret_cast<const jbyte*>(standard_utf8_str.c_str()));

  // Get the java.lang.String class
  jclass string_class = env->FindClass("java/lang/String");
  if (string_class == nullptr) {
    env->DeleteLocalRef(bytes);
    return nullptr;
  }

  // Get the constructor for String(byte[], String)
  jmethodID string_ctor =
      env->GetMethodID(string_class, "<init>", "([BLjava/lang/String;)V");
  if (string_ctor == nullptr) {
    env->DeleteLocalRef(string_class);
    env->DeleteLocalRef(bytes);
    return nullptr;
  }

  // Create a jstring for the charset name "UTF-8"
  jstring charset_name = env->NewStringUTF("UTF-8");
  if (charset_name == nullptr) {
    env->DeleteLocalRef(string_class);
    env->DeleteLocalRef(bytes);
    return nullptr;
  }

  // Create the new String object
  jstring result =
      (jstring)env->NewObject(string_class, string_ctor, bytes, charset_name);

  // Clean up local references
  env->DeleteLocalRef(bytes);
  env->DeleteLocalRef(string_class);
  env->DeleteLocalRef(charset_name);

  return result;
}

jobjectArray ToJavaStringArray(JNIEnv* env,
                               const std::vector<std::string>& strings) {
  jclass string_class = env->FindClass("java/lang/String");
  if (string_class == nullptr) {
    return nullptr;
  }
  ScopedLocalRef<jclass> scoped_string_class(env, string_class);
  jobjectArray array =
      env->NewObjectArray(static_cast<jsize>(strings.size()), string_class,
                          /*initialElement=*/nullptr);
  if (array == nullptr) {
    return nullptr;
  }
  ScopedLocalRef<jobjectArray> scoped_array(env, array);
  for (size_t i = 0; i < strings.size(); ++i) {
    ScopedLocalRef<jstring> jstr(env, NewStringStandardUTF(env, strings[i]));
    if (jstr.get() == nullptr) {
      return nullptr;
    }
    env->SetObjectArrayElement(array, static_cast<jsize>(i), jstr.get());
  }
  return scoped_array.release();
}

ClassAndMethod GetClassAndMethod(JNIEnv* env, const char* class_name,
                                 const char* method_name,
                                 const char* signature) {
  jclass cls = env->FindClass(class_name);
  if (cls == nullptr) {
    return {ScopedLocalRef<jclass>(env, nullptr), nullptr};
  }
  ScopedLocalRef<jclass> scoped_cls(env, cls);
  jmethodID method_id = env->GetMethodID(cls, method_name, signature);
  if (method_id == nullptr) {
    return {ScopedLocalRef<jclass>(env, nullptr), nullptr};
  }
  return {std::move(scoped_cls), method_id};
}

std::vector<float> JFloatArrayToVector(JNIEnv* env, jfloatArray array) {
  jsize length = array != nullptr ? env->GetArrayLength(array) : 0;
  std::vector<float> result(length);
  if (length > 0) {
    env->GetFloatArrayRegion(array, 0, length, result.data());
  }
  return result;
}

jfloatArray ToJavaFloatArray(JNIEnv* env, const std::vector<float>& values) {
  jfloatArray array = env->NewFloatArray(static_cast<jsize>(values.size()));
  if (array != nullptr && !values.empty()) {
    env->SetFloatArrayRegion(array, 0, static_cast<jsize>(values.size()),
                             values.data());
  }
  return array;
}

JNIEnv* GetJniEnvAndAttach(JavaVM* jvm, bool* attached) {
  JNIEnv* env = nullptr;
  *attached = false;
  int get_env_stat =
      jvm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6);
  if (get_env_stat == JNI_EDETACHED) {
#if defined(__ANDROID__)
    if (jvm->AttachCurrentThread(&env, nullptr) == 0) {
#else
    if (jvm->AttachCurrentThread(reinterpret_cast<void**>(&env), nullptr) ==
        0) {
#endif
      *attached = true;
      return env;
    } else {
      ABSL_LOG(ERROR) << "Failed to attach to JVM.";
      return nullptr;
    }
  } else if (get_env_stat == JNI_OK) {
    return env;
  } else {
    ABSL_LOG(ERROR) << "Failed to get JNIEnv: GetEnv returned " << get_env_stat;
    return nullptr;
  }
}

}  // namespace litert::lm::jni
