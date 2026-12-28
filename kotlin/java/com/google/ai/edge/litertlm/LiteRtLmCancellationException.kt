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

import java.util.concurrent.CancellationException

/**
 * Exception thrown, or passed to the error callback of a stream, when an operation is cancelled
 * while it runs, e.g. with [Session.cancelProcess], [Session.close], or
 * [Conversation.cancelProcess].
 *
 * It is a [CancellationException], as coroutines expect, with [statusCode] [StatusCode.CANCELLED]
 * like the cancellation errors of the other LiteRT-LM APIs. Like every LiteRT-LM error with a
 * status code, it implements [LiteRtLmStatusException].
 */
class LiteRtLmCancellationException(message: String) :
  CancellationException(message), LiteRtLmStatusException {
  /** The status code of the error, always [StatusCode.CANCELLED]. */
  override val statusCode: StatusCode
    get() = StatusCode.CANCELLED
}
