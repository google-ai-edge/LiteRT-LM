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

import java.util.concurrent.CountDownLatch
import kotlin.concurrent.thread
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.buffer
import kotlinx.coroutines.flow.callbackFlow

/**
 * Manages the lifecycle of a LiteRT-LM session, providing an interface for interacting with the
 * native library.
 *
 * Create a session with [Engine.createSession]. A session keeps its [Engine] from being closed
 * until the session is closed: [Engine.close] throws while the engine has open sessions.
 *
 * The operations of a session must not overlap: they run one at a time, and while a stream (e.g.
 * [generateContentStream] or [runDecodeStream]) is running, only [cancel] and [close] can be
 * called, and the other operations throw [IllegalStateException]. The callbacks of a stream run on
 * a background thread and must not call the session's blocking operations.
 *
 * @param handle The pointer to the underlying native session object.
 * @param engine The engine that created the session.
 */
class Session internal constructor(private val handle: Long, private val engine: Engine) :
  AutoCloseable {
  /**
   * Guards the state below. It is only held for short periods, so that [cancel] can run while a
   * blocking operation holds [operationLock].
   */
  private val stateLock = Any()

  /** Serializes the native calls that use the session, and [close] with them. */
  private val operationLock = Any()

  /**
   * Serializes the native cancellation with the deletion of the native session. It is never
   * acquired while holding [stateLock].
   */
  private val nativeCancelLock = Any()

  /** Counted down when the native session is deleted. */
  private val nativeSessionDeleted = CountDownLatch(1)

  // Guarded by stateLock.
  private var closed = false
  private var cancelled = false
  private var deleted = false
  private var runningStream: StreamCallback? = null
  /** The thread that runs the user callback of the final response of a stream, if any. */
  private var finalCallbackThread: Thread? = null

  /**
   * Whether the session is alive and ready to be used, i.e. it was neither closed nor cancelled.
   */
  val isAlive: Boolean
    get() = synchronized(stateLock) { !closed && !cancelled }

  /**
   * Closes the session and releases the native session's resources. Calling it again has no effect.
   *
   * It waits for a running blocking operation to finish. If a stream is running, it cancels the
   * stream, whose callback then receives a [LiteRtLmCancellationException], and releases the native
   * resources when the stream ends.
   */
  override fun close() {
    var deleteNow = false
    var deleteInBackground = false
    var cancelStream = false
    synchronized(operationLock) {
      synchronized(stateLock) {
        if (closed) return
        closed = true
        if (runningStream != null) {
          // The stream's final callback deletes the native session; see streamDidEnd.
          cancelStream = !cancelled
          cancelled = true
        } else {
          deleted = true
          deleteNow = true
          // The native session waits for its tasks when it is deleted, so it can't be deleted on
          // the thread of its stream callback.
          deleteInBackground = Thread.currentThread() == finalCallbackThread
        }
      }
      when {
        cancelStream -> cancelNative()
        deleteInBackground -> deleteNativeSessionInBackground()
        deleteNow -> deleteNativeSession()
      }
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
   * @throws IllegalStateException if the session is not alive or a stream is running.
   * @throws LiteRtLmCancellationException if the prefill is cancelled with [cancel].
   */
  fun runPrefill(inputData: List<InputData>) {
    withOperation { LiteRtLmJni.nativeRunPrefill(handle, inputData.toTypedArray()) }
  }

  /**
   * Runs the decode step for the model to predict the response based on the input data added by
   * [runPrefill].
   *
   * This is a blocking call and the function will return when the decoding process is done.
   *
   * @return The generated content as a [String].
   * @throws IllegalStateException if the session is not alive or a stream is running.
   * @throws LiteRtLmCancellationException if the decode step is cancelled with [cancel].
   */
  fun runDecode(): String = withOperation { LiteRtLmJni.nativeRunDecode(handle) }

  /**
   * Runs the decode step for the model to predict the response based on the input data added by
   * [runPrefill], and streams the response.
   *
   * It returns right away, and the responses are streamed to [responseCallback] on a background
   * thread.
   *
   * @param responseCallback The callback to receive the streaming responses.
   * @throws IllegalStateException if the session is not alive or a stream is running.
   * @throws LiteRtLmJniException if the stream can't be started, e.g. if no input data was added by
   *   [runPrefill] since the last decode step.
   */
  fun runDecodeStream(responseCallback: ResponseCallback) {
    val unused = startDecodeStream(responseCallback)
  }

  /**
   * Runs the decode step for the model to predict the response based on the input data added by
   * [runPrefill], and returns the response as a [Flow] of text chunks.
   *
   * The decode step starts when the flow is collected. The flow completes after the last chunk. It
   * throws an [IllegalStateException] if the session is not alive or a stream is running, a
   * [LiteRtLmCancellationException] if the decode step is cancelled with [cancel] or [close], and a
   * [LiteRtLmJniException] if the stream can't be started or fails.
   *
   * If the collector is cancelled before the flow completes, e.g. with `take(1)`, the decode step
   * is cancelled like with [cancel], so the session can't be used anymore.
   *
   * @return A [Flow] of the generated text chunks.
   */
  fun runDecodeStream(): Flow<String> = responseFlow { startDecodeStream(it) }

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
   * @throws IllegalStateException if the session is not alive or a stream is running.
   * @throws LiteRtLmCancellationException if the generation is cancelled with [cancel].
   * @throws LiteRtLmJniException if [inputData] is empty or the generation fails.
   */
  fun generateContent(inputData: List<InputData>): String = withOperation {
    LiteRtLmJni.nativeGenerateContent(handle, inputData.toTypedArray())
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
   * @throws IllegalStateException if the session is not alive or a stream is running.
   * @throws LiteRtLmJniException if [inputData] is empty or the stream can't be started.
   */
  fun generateContentStream(inputData: List<InputData>, responseCallback: ResponseCallback) {
    val unused = startGenerateContentStream(inputData, responseCallback)
  }

  /**
   * Generates content from the provided [InputData] and previous input data added by [runPrefill],
   * and returns the response as a [Flow] of text chunks.
   *
   * This handles both the prefilling and decoding steps, which start when the flow is collected.
   * The flow completes after the last chunk. It throws an [IllegalStateException] if the session is
   * not alive or a stream is running, a [LiteRtLmCancellationException] if the generation is
   * cancelled with [cancel] or [close], and a [LiteRtLmJniException] if [inputData] is empty or
   * the stream can't be started or fails.
   *
   * If the collector is cancelled before the flow completes, e.g. with `take(1)`, the generation is
   * cancelled like with [cancel], so the session can't be used anymore.
   *
   * @param inputData An array of [InputData] to be processed by the model. It is added after the
   *   input data added by [runPrefill], if any. Must not be empty: the native session rejects empty
   *   input. To only run the decode step on the input data added by [runPrefill], call
   *   [runDecodeStream] instead.
   * @return A [Flow] of the generated text chunks.
   */
  fun generateContentStream(inputData: List<InputData>): Flow<String> = responseFlow {
    startGenerateContentStream(inputData, it)
  }

  /**
   * Gets the benchmark info of the session, e.g. the token counts and speeds of its last prefill
   * and decode steps.
   *
   * It requires setting [ExperimentalFlags.enableBenchmark] to `true` before initializing the
   * engine.
   *
   * @return The benchmark info.
   * @throws IllegalStateException if the session is not alive or a stream is running.
   * @throws LiteRtLmJniException if the benchmark is not enabled.
   */
  @ExperimentalApi
  fun getBenchmarkInfo(): BenchmarkInfo = withOperation {
    LiteRtLmJni.nativeSessionGetBenchmarkInfo(handle)
  }

  /**
   * Scores target texts given the input data added by [runPrefill].
   *
   * Pass one target text, or several target texts that are each a single token: several targets are
   * all scored from the logits of one decode step.
   *
   * Every call changes the session's state: to score targets one by one from the same prefilled
   * input data, score each of them in a clone of the session made with [clone] before scoring. The
   * scores are usually more meaningful on raw text, i.e. in a session created with
   * [SessionConfig.applyPromptTemplate] set to `false`.
   *
   * This is a blocking call and the function will return when the scoring is done.
   *
   * @param targets The target texts to score. Must not be empty.
   * @return The scores of the target texts, in the order of [targets].
   * @throws IllegalArgumentException if [targets] is empty.
   * @throws IllegalStateException if the session is not alive or a stream is running.
   * @throws LiteRtLmCancellationException if the scoring is cancelled with [cancel].
   * @throws LiteRtLmJniException if [targets] is invalid or the scoring fails.
   */
  fun runTextScoring(targets: List<String>): List<TextScore> {
    require(targets.isNotEmpty()) { "targets must not be empty." }
    // A copy, so that the texts match the scores even if the caller changes [targets] meanwhile.
    val targetArray = targets.toTypedArray()
    val result = withOperation {
      LiteRtLmJni.nativeRunTextScoring(handle, targetArray, storeTokenLengths = true)
    }
    // INTERNAL: the native layer returned an invalid result.
    val tokenLengths =
      result.tokenLengths
        ?: throw LiteRtLmIllegalStateException(
          "The native text scoring didn't return the token lengths.",
          StatusCode.INTERNAL,
        )
    return targetArray.mapIndexed { index, target ->
      TextScore(
        text = target,
        score = result.scores[index],
        tokenLength = tokenLengths[index],
        tokenScores = result.tokenScores?.get(index)?.toList() ?: emptyList(),
      )
    }
  }

  /**
   * Cancels any ongoing inference process (prefill or decode). It can be called while another
   * thread runs a blocking operation or while a stream is running, including from the stream's
   * callback.
   *
   * The interrupted operation throws a [LiteRtLmCancellationException], a
   * [java.util.concurrent.CancellationException] whose status code is [StatusCode.CANCELLED]: a
   * blocking operation ([runPrefill], [runDecode], [generateContent], [runTextScoring]) throws it
   * instead of returning partial output, and a stream calls [ResponseCallback.onError] with it or
   * its [Flow] throws it. A cancellation that lands right before an operation starts doesn't
   * interrupt it: that operation runs to its end. Blocking operations don't stop when their
   * coroutine is cancelled: to cancel one with its coroutine, call this function when the
   * coroutine is cancelled.
   *
   * The session can't be used afterwards ([isAlive] is `false`), even if nothing was running,
   * because the native session must not be reused after a cancellation: its operations throw
   * [LiteRtLmIllegalStateException] with [StatusCode.FAILED_PRECONDITION]. [close] still works.
   * Clone the session with [clone] before running an operation that may be cancelled to keep its
   * state, and close the cancelled session. Calling it again has no effect.
   *
   * @throws IllegalStateException if the session is closed.
   */
  fun cancel() {
    synchronized(stateLock) {
      // FAILED_PRECONDITION: the session is used after it was closed.
      checkState(!closed) { "Session is not alive." }
      if (cancelled) return
      cancelled = true
    }
    cancelNative()
  }

  /**
   * Same as [cancel].
   *
   * @throws IllegalStateException if the session is closed.
   */
  @Deprecated(message = "Use cancel instead.", replaceWith = ReplaceWith("cancel()"))
  fun cancelProcess() {
    cancel()
  }

  /**
   * Clones the current session into a new [Session] instance sharing the current KV cache state and
   * configuration.
   *
   * @return A new [Session] instance with the cloned state.
   * @throws IllegalStateException if the session is not alive or a stream is running.
   * @throws LiteRtLmJniException if the native clone operation fails.
   */
  fun clone(): Session = withOperation {
    val clonedSession = Session(LiteRtLmJni.nativeCloneSession(handle), engine)
    engine.registerSession(clonedSession)
    clonedSession
  }

  /** Whether the session is closed, even if its native session is not deleted yet. */
  internal val isClosed: Boolean
    get() = synchronized(stateLock) { closed }

  /** Waits until the native session is deleted. */
  internal fun awaitNativeSessionDeleted() {
    nativeSessionDeleted.await()
  }

  /**
   * Runs [block] while holding [operationLock].
   *
   * @throws IllegalStateException if the session is not alive or a stream is running.
   */
  private inline fun <T> withOperation(block: () -> T): T =
    synchronized(operationLock) {
      synchronized(stateLock) { checkCanStartOperation() }
      block()
    }

  /** Throws [IllegalStateException] if the session is not alive or a stream is running. */
  private fun checkCanStartOperation() {
    // Both are FAILED_PRECONDITION, the code for an operation in the wrong state: the session is
    // dead after close() and cancel(), and its operations can't overlap with a stream.
    checkState(!closed && !cancelled) { "Session is not alive." }
    checkState(runningStream == null) { "A stream is running in the session." }
  }

  private fun startDecodeStream(responseCallback: ResponseCallback): StreamCallback =
    startStream(responseCallback) { LiteRtLmJni.nativeRunDecodeAsync(handle, it) }

  private fun startGenerateContentStream(
    inputData: List<InputData>,
    responseCallback: ResponseCallback,
  ): StreamCallback =
    startStream(responseCallback) {
      LiteRtLmJni.nativeGenerateContentStream(handle, inputData.toTypedArray(), it)
    }

  /**
   * Starts a stream with [start], which calls the native streaming function with the given JNI
   * callback, and registers it as the running stream until it ends.
   *
   * @throws IllegalStateException if the session is not alive or a stream is running.
   */
  private fun startStream(
    responseCallback: ResponseCallback,
    start: (StreamCallback) -> Unit,
  ): StreamCallback =
    synchronized(operationLock) {
      val stream = StreamCallback(responseCallback)
      synchronized(stateLock) {
        checkCanStartOperation()
        runningStream = stream
      }
      try {
        start(stream)
      } catch (e: Throwable) {
        // The stream didn't start, so its callback won't be called.
        synchronized(stateLock) {
          if (runningStream === stream) {
            runningStream = null
          }
        }
        throw e
      }
      stream
    }

  /**
   * Unregisters [stream], which ended.
   *
   * @return Whether the caller must delete the native session, because the session was closed while
   *   the stream was running.
   */
  private fun streamDidEnd(stream: StreamCallback): Boolean =
    synchronized(stateLock) {
      if (runningStream === stream) {
        runningStream = null
      }
      if (closed && !deleted) {
        deleted = true
        true
      } else {
        finalCallbackThread = Thread.currentThread()
        false
      }
    }

  /**
   * Cancels [stream], whose flow collector was cancelled, if it is still running. The session can't
   * be used afterwards, as after [cancel].
   */
  private fun cancelStream(stream: StreamCallback) {
    synchronized(stateLock) {
      if (runningStream !== stream || closed || cancelled) return
      cancelled = true
    }
    cancelNative()
  }

  /** Cancels the native process unless the native session is deleted. */
  private fun cancelNative() {
    synchronized(nativeCancelLock) {
      if (nativeSessionDeleted.count == 0L) return
      LiteRtLmJni.nativeCancelProcess(handle)
    }
  }

  private fun deleteNativeSession() {
    synchronized(nativeCancelLock) {
      try {
        LiteRtLmJni.nativeDeleteSession(handle)
      } finally {
        // Always unregisters the session and counts down, so that Engine.close() can't wait forever
        // if the native deletion throws. Unregisters it before counting down, so that
        // Engine.close() doesn't see it after awaitNativeSessionDeleted() returns.
        engine.unregisterSession(this)
        nativeSessionDeleted.countDown()
      }
    }
  }

  /** Deletes the native session on another thread, e.g. when called from a stream callback. */
  private fun deleteNativeSessionInBackground() {
    thread(name = "LiteRtLmSessionDelete", isDaemon = true) { deleteNativeSession() }
  }

  /**
   * Forwards the responses of a native stream to [callback], and unregisters the stream when it
   * ends.
   */
  private inner class StreamCallback(private val callback: ResponseCallback) :
    LiteRtLmJni.JniInferenceCallback {
    override fun onNext(response: String) {
      callback.onNext(response)
    }

    override fun onDone() {
      finish { callback.onDone() }
    }

    override fun onError(statusCode: Int, message: String) {
      val throwable =
        if (statusCode == StatusCode.CANCELLED.value) {
          LiteRtLmCancellationException(message)
        } else {
          LiteRtLmJniException("Status Code: $statusCode. Message: $message", statusCode)
        }
      finish { callback.onError(throwable) }
    }

    /** Unregisters the stream, then calls [deliver] with the final response. */
    private inline fun finish(deliver: () -> Unit) {
      if (streamDidEnd(this)) {
        deleteNativeSessionInBackground()
        deliver()
        return
      }
      try {
        deliver()
      } finally {
        synchronized(stateLock) { finalCallbackThread = null }
      }
    }
  }

  /**
   * Returns a [Flow] that starts a stream with [start] when it is collected, and emits the stream's
   * responses. Cancelling the collector cancels the stream if it is still running.
   */
  private fun responseFlow(start: (ResponseCallback) -> StreamCallback): Flow<String> =
    callbackFlow {
        val stream =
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
        // Called when the stream ends, or when the collector is cancelled before.
        awaitClose { cancelStream(stream) }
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

/**
 * The score of one target text, returned by [Session.runTextScoring].
 *
 * @property text The scored target text.
 * @property score The log likelihood of [text] given the prefilled input data: the sum of the log
 *   probabilities of its tokens.
 * @property tokenLength The number of tokens of [text].
 * @property tokenScores The log likelihood of each token of [text], or an empty list if the runtime
 *   didn't report them.
 */
data class TextScore(
  val text: String,
  val score: Float,
  val tokenLength: Int,
  val tokenScores: List<Float>,
)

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
   * @param throwable The error that occurred. This will be a [LiteRtLmCancellationException] if the
   *   stream was cancelled normally, and a [LiteRtLmJniException] for other errors.
   */
  fun onError(throwable: Throwable) {}
}
