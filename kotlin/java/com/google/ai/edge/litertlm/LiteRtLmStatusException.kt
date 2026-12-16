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
 * Every LiteRT-LM error that carries a status code implements this interface.
 *
 * The LiteRT-LM errors extend different exception classes, so that existing catch blocks keep
 * working: e.g. [LiteRtLmJniException] is a [RuntimeException], and [LiteRtLmIllegalStateException]
 * is an [IllegalStateException]. Use this interface to read the status code of any of them:
 * ```kotlin
 * try {
 *   conversation.sendMessage("Hello")
 * } catch (e: Exception) {
 *   when ((e as? LiteRtLmStatusException)?.statusCode) {
 *     StatusCode.FAILED_PRECONDITION -> { /* e.g. the conversation is closed */ }
 *     else -> throw e
 *   }
 * }
 * ```
 *
 * Argument checks done in Kotlin before calling the native layer still throw a plain
 * [IllegalArgumentException] without a status code: they report a misuse of the API before any
 * LiteRT-LM operation runs.
 */
interface LiteRtLmStatusException {
  /** The status code of the error. */
  val statusCode: StatusCode
}

/**
 * Exception thrown by the Kotlin layer when an operation can't run in the current state, e.g. on a
 * closed session.
 *
 * It is an [IllegalStateException], which these errors were before they had a status code, so that
 * existing `catch (e: IllegalStateException)` blocks keep working, and it carries the status code
 * that `absl::StatusCode` defines for the error:
 * - [StatusCode.FAILED_PRECONDITION]: the object is used after it was closed or cancelled, or
 *   before it was initialized, or while a stream is running.
 * - [StatusCode.RESOURCE_EXHAUSTED]: the model called tools in more rounds than allowed in a turn.
 * - [StatusCode.INTERNAL]: the native layer returned an invalid result.
 *
 * @property statusCode The status code of the error.
 */
class LiteRtLmIllegalStateException(message: String, override val statusCode: StatusCode) :
  IllegalStateException(message), LiteRtLmStatusException

/**
 * Throws a [LiteRtLmIllegalStateException] with [statusCode] and the message of [lazyMessage] if
 * [value] is false, like [check] but with a status code.
 */
internal inline fun checkState(
  value: Boolean,
  statusCode: StatusCode = StatusCode.FAILED_PRECONDITION,
  lazyMessage: () -> String,
) {
  if (!value) throw LiteRtLmIllegalStateException(lazyMessage(), statusCode)
}
