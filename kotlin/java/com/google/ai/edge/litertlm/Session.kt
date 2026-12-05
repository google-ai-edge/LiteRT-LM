/*
 * Copyright 2025 Google LLC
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
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.callbackFlow

/**
 * Manages the lifecycle of a LiteRT-LM session, providing an interface for interacting with the
 * native library.
 *
 * @param handle The pointer to the underlying native session object.
 */
class Session(private val handle: Long) : AutoCloseable {
  private val _isAlive = AtomicBoolean(true)

  /** Whether the session is alive and ready to be used, */
  val isAlive: Boolean
    get() = _isAlive.get()

  /**
   * Closes the session and releases the native session's resources.
   *
   * @throws IllegalStateException if the session has already been closed.
   */
  override fun close() {
    if (_isAlive.compareAndSet(true, false)) {
      LiteRtLmJni.nativeDeleteSession(handle)
    } else {
      throw IllegalStateException("Session is closed already.")
    }
  }

  /**
   * Adds the [InputData] and starts the prefilling process.
   *
   * User can break down their [InputData] into multiple chunks and call this function multiple
   * times.
   *
   * This is a blocking call and the function will return when the prefill process is done.
   *
   * @param inputData An array of [InputData] to be processed by the model.
   * @throws IllegalStateException if the session is not alive.
   */
  fun runPrefill(inputData: List<InputData>) {
    checkIsAlive()
    return LiteRtLmJni.nativeRunPrefill(handle, inputData.toTypedArray())
  }

  /**
   * Runs the decode step for the model to predict the response based on the input data added by
   * [runPrefill].
   *
   * This is a blocking call and the function will return when the decoding process is done.
   *
   * @return The generated content as a [String].
   * @throws IllegalStateException if the session is not alive.
   */
  fun runDecode(): String {
    checkIsAlive()
    return LiteRtLmJni.nativeRunDecode(handle)
  }

  /**
   * Runs the decode step for the model to predict the response based on the input data added by
   * [runPrefill], and streams the response.
   *
   * It returns right away, and the responses are streamed to [responseCallback] on a background
   * thread.
   *
   * @param responseCallback The callback to receive the streaming responses.
   * @throws IllegalStateException if the session is not alive.
   * @throws LiteRtLmJniException if the stream can't be started, e.g. if no input data was added by
   *   [runPrefill] since the last decode step.
   */
  fun runDecodeStream(responseCallback: ResponseCallback) {
    checkIsAlive()
    LiteRtLmJni.nativeRunDecodeAsync(handle, JniInferenceCallbackImpl(responseCallback))
  }

  /**
   * Runs the decode step for the model to predict the response based on the input data added by
   * [runPrefill], and returns the response as a [Flow] of text chunks.
   *
   * The decode step starts when the flow is collected. The flow completes after the last chunk. It
   * throws an [IllegalStateException] if the session is not alive, a
   * [java.util.concurrent.CancellationException] if the decode step is cancelled with
   * [cancelProcess], and a [LiteRtLmJniException] if the stream can't be started or fails.
   *
   * @return A [Flow] of the generated text chunks.
   */
  fun runDecodeStream(): Flow<String> = responseFlow { runDecodeStream(it) }

  /**
   * Runs the decode step for the model to predict the response based on the input data added by
   * [runPrefill], and streams the response to [responseCallback].
   *
   * Deprecated: use [runDecodeStream] instead, which has the same parameters and behavior.
   */
  @Deprecated(
    message = "Use runDecodeStream instead.",
    replaceWith = ReplaceWith("runDecodeStream(responseCallback)"),
  )
  fun runDecodeAsync(responseCallback: ResponseCallback) {
    runDecodeStream(responseCallback)
  }

  /**
   * Runs the decode step for the model to predict the response based on the input data added by
   * [runPrefill], and returns the response as a [Flow] of text chunks.
   *
   * Deprecated: use [runDecodeStream] instead, which has the same behavior.
   */
  @Deprecated(
    message = "Use runDecodeStream instead.",
    replaceWith = ReplaceWith("runDecodeStream()"),
  )
  fun runDecodeAsync(): Flow<String> = runDecodeStream()

  /**
   * Generates content from the provided [InputData] and any previous input data added by
   * [runPrefill].
   *
   * This handles both the prefilling and decoding steps.
   *
   * @param inputData An array of [InputData] to be processed by the model. It is added after the
   *   input data added by [runPrefill], if any. Must not be empty: the native session rejects empty
   *   input. To only run the decode step on the input data added by [runPrefill], call [runDecode]
   *   instead.
   * @return The generated content as a [String].
   * @throws IllegalStateException if the session is not alive.
   * @throws LiteRtLmJniException if [inputData] is empty or the generation fails.
   */
  fun generateContent(inputData: List<InputData>): String {
    checkIsAlive()
    return LiteRtLmJni.nativeGenerateContent(handle, inputData.toTypedArray())
  }

  /**
   * Generates content from the provided [InputData] and previous input data added by [runPrefill].
   *
   * This handles both the prefilling and decoding steps. It returns right away, and the responses
   * are streamed to [responseCallback] on a background thread.
   *
   * @param inputData An array of [InputData] to be processed by the model. It is added after the
   *   input data added by [runPrefill], if any. Must not be empty: the native session rejects empty
   *   input. To only run the decode step on the input data added by [runPrefill], call [runDecode]
   *   instead.
   * @param responseCallback The callback to receive the streaming responses.
   * @throws IllegalStateException if the session is not alive.
   * @throws LiteRtLmJniException if [inputData] is empty or the stream can't be started.
   */
  fun generateContentStream(inputData: List<InputData>, responseCallback: ResponseCallback) {
    checkIsAlive()
    val jniCallback = JniInferenceCallbackImpl(responseCallback)
    LiteRtLmJni.nativeGenerateContentStream(handle, inputData.toTypedArray(), jniCallback)
  }

  /**
   * Generates content from the provided [InputData] and previous input data added by [runPrefill],
   * and returns the response as a [Flow] of text chunks.
   *
   * This handles both the prefilling and decoding steps, which start when the flow is collected.
   * The flow completes after the last chunk. It throws an [IllegalStateException] if the session is
   * not alive, a [java.util.concurrent.CancellationException] if the generation is cancelled with
   * [cancelProcess], and a [LiteRtLmJniException] if [inputData] is empty or the stream can't be
   * started or fails.
   *
   * @param inputData An array of [InputData] to be processed by the model. It is added after the
   *   input data added by [runPrefill], if any. Must not be empty: the native session rejects empty
   *   input. To only run the decode step on the input data added by [runPrefill], call
   *   [runDecodeStream] instead.
   * @return A [Flow] of the generated text chunks.
   */
  fun generateContentStream(inputData: List<InputData>): Flow<String> = responseFlow {
    generateContentStream(inputData, it)
  }

  private inner class JniInferenceCallbackImpl(private val callback: ResponseCallback) :
    LiteRtLmJni.JniInferenceCallback {
    override fun onNext(response: String) {
      callback.onNext(response)
    }

    override fun onDone() {
      callback.onDone()
    }

    override fun onError(statusCode: Int, message: String) {
      if (statusCode == 1) { // StatusCode::kCancelled
        callback.onError(CancellationException(message))
      } else {
        callback.onError(LiteRtLmJniException("Status Code: $statusCode. Message: $message"))
      }
    }
  }

  /**
   * Gets the benchmark info of the session, e.g. the token counts and speeds of its last prefill
   * and decode steps.
   *
   * It requires setting [ExperimentalFlags.enableBenchmark] to `true` before initializing the
   * engine.
   *
   * @return The benchmark info.
   * @throws IllegalStateException if the session is not alive.
   * @throws LiteRtLmJniException if the benchmark is not enabled.
   */
  @ExperimentalApi
  fun getBenchmarkInfo(): BenchmarkInfo {
    checkIsAlive()
    return LiteRtLmJni.nativeSessionGetBenchmarkInfo(handle)
  }

  /**
   * Cancels any ongoing inference process (prefill or decode).
   *
   * A cancelled stream calls [ResponseCallback.onError] with a
   * [java.util.concurrent.CancellationException]. If there is no ongoing inference process, it
   * doesn't throw.
   *
   * Note: The native session must not be reused after a cancellation: its state is undefined
   * afterwards, so its later operations may fail or behave incorrectly. Clone the session with
   * [clone] before running an operation that may be cancelled to keep its state, and close the
   * cancelled session.
   *
   * @throws IllegalStateException if the session is not alive.
   */
  fun cancelProcess() {
    checkIsAlive()
    LiteRtLmJni.nativeCancelProcess(handle)
  }

  /**
   * Clones the current session into a new [Session] instance sharing the current KV cache state and
   * configuration.
   *
   * @return A new [Session] instance with the cloned state.
   * @throws IllegalStateException if the session is not alive.
   * @throws LiteRtLmJniException if the native clone operation fails.
   */
  fun clone(): Session {
    checkIsAlive()
    return Session(LiteRtLmJni.nativeCloneSession(handle))
  }

  /**
   * Returns debug info for the session, or `null` if debugging is disabled or unsupported.
   *
   * @return The [SessionDebugInfo] for the session, or `null`.
   * @throws IllegalStateException if the session is not alive.
   */
  @ExperimentalApi
  fun getSessionDebugInfo(): SessionDebugInfo? {
    checkIsAlive()
    return LiteRtLmJni.nativeGetSessionDebugInfo(handle)?.let { SessionDebugInfo(it) }
  }

  /**
   * Deletes all AI Edge Debugger captures of this session
   * (`<cache_dir>/litert_lm_debugger/<session_id>/`) while keeping the session open for subsequent
   * turns.
   *
   * Succeeds without doing anything when the debugger is not enabled for the session. Must not be
   * called from inside a [ResponseCallback].
   *
   * @throws IllegalStateException if the session is not alive.
   * @throws LiteRtLmJniException if the session has active tasks, or if deletion fails.
   */
  @ExperimentalApi
  fun deleteDebugCaptures() {
    checkIsAlive()
    LiteRtLmJni.nativeDeleteSessionDebugCaptures(handle)
  }

  /** Throws [IllegalStateException] if the session is not alive. */
  private fun checkIsAlive() {
    check(isAlive) { "Session is not alive." }
  }

  /**
   * Returns a [Flow] that starts a stream with [start] when it is collected, and emits the stream's
   * responses.
   */
  private fun responseFlow(start: (ResponseCallback) -> Unit): Flow<String> =
    callbackFlow {
        start(
          object : ResponseCallback {
            override fun onNext(response: String) {
              // The channel is unlimited, so this doesn't fail unless the flow is closed.
              val unused = trySend(response)
            }

            override fun onDone() {
              close()
            }

            override fun onError(throwable: Throwable) {
              close(throwable)
            }
          }
        )
        awaitClose {}
      }
      .buffer(Channel.UNLIMITED)
}

/**
 * A sealed class representing the input data that can be provided to the LiteRT-LM.
 *
 * This corresponds to the native `InputData` in
 * runtime/engine/io_types.h.
 */
sealed class InputData {
  /**
   * Represents text input.
   *
   * @param text The input string.
   */
  data class Text(val text: String) : InputData()

  /**
   * Represents audio input.
   *
   * Supported format: WAV.
   *
   * @param bytes The raw audio data.
   */
  // TODO(b/439003966): add Android-friendly methods to create audio input data.
  data class Audio(val bytes: ByteArray) : InputData()

  /**
   * Represents image input.
   *
   * Supported format: PNG and JPG.
   *
   * @param bytes The raw image data.
   */
  // TODO(b/439003966): add Android-friendly methods to create image input data.
  data class Image(val bytes: ByteArray) : InputData()
}

/** An callback for receiving streaming responses. */
interface ResponseCallback {
  /**
   * Called when a new response is available.
   *
   * @param response The response chunk.
   */
  fun onNext(response: String) {}

  /** Called when the stream is complete. */
  fun onDone() {}

  /**
   * Called when an error occurs.
   *
   * @param throwable The error that occurred. This will be a
   *   [java.util.concurrent.CancellationException] if the stream was cancelled normally, and a
   *   [LiteRtLmJniException] for other errors.
   */
  fun onError(throwable: Throwable) {}
}

/**
 * Debug info for a [Session] or [Conversation].
 *
 * @property captureDir Capture directory path relative to [EngineConfig.cacheDir] (for example,
 *   `"litert_lm_debugger/0"`).
 */
@ExperimentalApi data class SessionDebugInfo(val captureDir: String)
