/*
 * Copyright 2025 Google LLC.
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
package com.google.ai.edge.litertlm

/**
 * Exception thrown from the LiteRT LM JNI layer.
 *
 * The JVM has no way to statically verify that the native C/C++ code will only throw exceptions
 * declared in the Java method's throws signature. Hence, throwing an exception extending the
 * RuntimeException (an unchecked exception).
 *
 * It implements [LiteRtLmStatusException], like every Kotlin LiteRT-LM error with a status code.
 *
 * @property statusCode The status code of the error, e.g. [StatusCode.NOT_FOUND] if the model file
 *   doesn't exist. Errors of the native runtime keep its status code, both when a call throws and
 *   when a stream fails. It is [StatusCode.UNKNOWN] if the exception is created without one.
 */
class LiteRtLmJniException
@JvmOverloads
constructor(message: String, override val statusCode: StatusCode = StatusCode.UNKNOWN) :
  RuntimeException(message), LiteRtLmStatusException {

  /**
   * Creates an exception with the numeric value of its status code, e.g. of an `absl::Status`.
   * Called by the native layer.
   */
  internal constructor(
    message: String,
    statusCodeValue: Int,
  ) : this(message, StatusCode.fromValue(statusCodeValue))
}
