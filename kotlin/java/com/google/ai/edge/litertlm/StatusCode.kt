/*
 * Copyright 2026 Google LLC.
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
 * The status code of a LiteRT-LM error, e.g. [LiteRtLmJniException.statusCode].
 *
 * The names and values match `absl::StatusCode`, which the native runtime reports, and the C API's
 * `LiteRtLmStatusCode`.
 *
 * @property value The numeric value of the status code.
 */
enum class StatusCode(val value: Int) {
  OK(0),
  CANCELLED(1),
  UNKNOWN(2),
  INVALID_ARGUMENT(3),
  DEADLINE_EXCEEDED(4),
  NOT_FOUND(5),
  ALREADY_EXISTS(6),
  PERMISSION_DENIED(7),
  RESOURCE_EXHAUSTED(8),
  FAILED_PRECONDITION(9),
  ABORTED(10),
  OUT_OF_RANGE(11),
  UNIMPLEMENTED(12),
  INTERNAL(13),
  UNAVAILABLE(14),
  DATA_LOSS(15),
  UNAUTHENTICATED(16);

  companion object {
    /** Returns the status code with the given [value], or [UNKNOWN] if there is none. */
    @JvmStatic
    fun fromValue(value: Int): StatusCode = entries.firstOrNull { it.value == value } ?: UNKNOWN
  }
}
