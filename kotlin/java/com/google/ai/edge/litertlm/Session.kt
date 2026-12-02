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
   * Scores candidate target texts against the current prefilled session context.
   *
   * Pass one target text (arbitrary token length), or several target texts that are each a single
   * token. Scoring advances the session's KV cache; call [saveCheckpoint] before scoring and
   * [rewindToCheckpoint] between multi-token candidates to share a common prefill.
   *
   * @param targetText Candidate continuation strings to score.
   * @param storeTokenLengths Whether to populate [Responses.tokenLengths] with the token count of
   *   each target text.
   * @return [Responses] containing total log-likelihood [Responses.scores], optional
   *   [Responses.tokenLengths], and per-token [Responses.tokenScores].
   * @throws IllegalStateException if the session is not alive.
   * @throws LiteRtLmJniException if the native scoring call fails.
   */
  @JvmOverloads
  fun runTextScoring(targetText: List<String>, storeTokenLengths: Boolean = false): Responses {
    checkIsAlive()
    return LiteRtLmJni.nativeRunTextScoring(handle, targetText.toTypedArray(), storeTokenLengths)
      .toResponses()
  }

  /**
   * Saves the current session step under [label] so the session can later be rewound with
   * [rewindToCheckpoint]. If [label] already exists, its step is overwritten.
   *
   * @throws IllegalStateException if the session is not alive.
   * @throws LiteRtLmJniException if saving the checkpoint fails.
   */
  fun saveCheckpoint(label: String) {
    checkIsAlive()
    LiteRtLmJni.nativeSaveCheckpoint(handle, label)
  }

  /**
   * Rewinds the session to a previously saved checkpoint [label]. Any checkpoints saved after the
   * restored step are removed.
   *
   * @throws IllegalStateException if the session is not alive.
   * @throws LiteRtLmJniException if [label] does not exist or rewinding fails.
   */
  fun rewindToCheckpoint(label: String) {
    checkIsAlive()
    LiteRtLmJni.nativeRewindToCheckpoint(handle, label)
  }

  /**
   * Rewinds the session to a specific token [step].
   *
   * @throws IllegalStateException if the session is not alive.
   * @throws LiteRtLmJniException if [step] is invalid or rewinding fails.
   */
  fun rewindToStep(step: Int) {
    checkIsAlive()
    LiteRtLmJni.nativeRewindToStep(handle, step)
  }

  /**
   * Returns the current token step of the session.
   *
   * @throws IllegalStateException if the session is not alive.
   * @throws LiteRtLmJniException if querying the current step fails.
   */
  fun getCurrentStep(): Int {
    checkIsAlive()
    return LiteRtLmJni.nativeGetCurrentStep(handle)
  }

  /** Throws [IllegalStateException] if the session is not alive. */
  private fun checkIsAlive() {
    check(isAlive) { "Session is not alive." }
  }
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
 * Container for model responses returned by [Session.runTextScoring] and
 * [Conversation.runTextScoring].
 *
 * @property texts The target texts scored by the model, in the order of `targetText`.
 * @property scores Total log-likelihood score for each target text, in the order of `targetText`.
 * @property tokenLengths Number of tokens in each target text when `storeTokenLengths` is `true`,
 *   or empty when `false`.
 * @property tokenScores Per-token log-likelihood scores for each target text when available.
 */
data class Responses
@JvmOverloads
constructor(
  val texts: List<String> = emptyList(),
  val scores: List<Float> = emptyList(),
  val tokenLengths: List<Int> = emptyList(),
  val tokenScores: List<List<Float>> = emptyList(),
)
