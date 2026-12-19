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

import com.google.gson.JsonArray
import java.util.concurrent.ConcurrentHashMap
import kotlin.jvm.Volatile

/**
 * Manages the lifecycle of a LiteRT-LM engine, providing an interface for interacting with the
 * underlying native library.
 *
 * Example usage:
 * ```
 * val config = EngineConfig(modelPath = "...")
 * val engine = Engine(config)
 * engine.initialize()
 * ...
 * engine.close()
 * ```
 *
 * @param engineConfig The configuration for the engine.
 */
class Engine(val engineConfig: EngineConfig) : AutoCloseable {
  // A lock to protect access to the engine's state and native handle.
  private val lock = Any()

  /**
   * The native handle to the LiteRT-LM engine. A non-null value indicates an initialized engine.
   *
   * `@Volatile` ensures that changes to the handle are immediately visible across all threads.
   */
  @Volatile private var handle: Long? = null

  /**
   * The sessions created from the engine whose native sessions are not deleted yet. It is
   * concurrent so that sessions can unregister themselves without [lock], e.g. while [close] waits
   * for them.
   */
  private val sessions: MutableSet<Session> = ConcurrentHashMap.newKeySet()

  /** Returns `true` if the engine is initialized and ready for use; `false` otherwise. */
  fun isInitialized(): Boolean {
    return handle != null
  }

  /**
   * Initializes the native LiteRT-LM engine.
   *
   * **Note:** This operation can take a significant amount of time (e.g., 10 seconds) depending on
   * the model size and device hardware. It is strongly recommended to call this method on a
   * background thread to avoid blocking the main thread.
   *
   * @throws IllegalStateException if the engine has already been initialized.
   */
  fun initialize() {
    synchronized(lock) {
      // FAILED_PRECONDITION: the engine can only be initialized once. Still an
      // IllegalStateException for existing callers.
      checkState(!isInitialized()) { "Engine is already initialized." }

      val mainBackendNumThreads =
        (engineConfig.backend as? Backend.CPU)
          ?.let { it.threadCount ?: it.numOfThreads }
          ?.let { if (it > 0) it else -1 } ?: -1
      val audioBackendNumThreads =
        (engineConfig.audioBackend as? Backend.CPU)
          ?.let { it.threadCount ?: it.numOfThreads }
          ?.let { if (it > 0) it else -1 } ?: -1

      // Keep backward compatibility with the deprecated
      // ExperimentalFlags.enableSpeculativeDecoding; the native side uses it only when
      // EngineConfig.speculativeDecodingConfig sets no mode.
      @Suppress("DEPRECATION")
      handle =
        LiteRtLmJni.nativeCreateEngine(
          engineConfig.modelPath,
          // convert the null value to "" to let the engine choose the backend.
          engineConfig.backend?.name ?: "",
          // convert the null value to "" to avoid passing nullable object in JNI.
          engineConfig.visionBackend?.name ?: "",
          engineConfig.audioBackend?.name ?: "",
          // convert the null value to -1 to avoid passing nullable object in JNI.
          engineConfig.maxNumTokens ?: -1,
          engineConfig.maxNumImages ?: -1,
          engineConfig.cacheDir ?: "",
          @OptIn(ExperimentalApi::class) ExperimentalFlags.enableBenchmark,
          @OptIn(ExperimentalApi::class) ExperimentalFlags.enableSpeculativeDecoding,
          (engineConfig.backend as? Backend.NPU)?.nativeLibraryDir ?: "",
          (engineConfig.visionBackend as? Backend.NPU)?.nativeLibraryDir ?: "",
          (engineConfig.audioBackend as? Backend.NPU)?.nativeLibraryDir ?: "",
          mainBackendNumThreads,
          audioBackendNumThreads,
          @OptIn(ExperimentalApi::class) ExperimentalFlags.visualTokenBudget ?: -1,
          engineConfig.activationDataType?.value ?: -1,
          @OptIn(ExperimentalApi::class) ExperimentalFlags.enableYnnpack,
          engineConfig.speculativeDecodingConfig?.mode?.value,
          engineConfig.speculativeDecodingConfig?.lenience,
          @OptIn(ExperimentalApi::class) ExperimentalFlags.gpuUseIrModel,
          @OptIn(ExperimentalApi::class) ExperimentalFlags.enableNeonForNpuGreedySampling,
          @OptIn(ExperimentalApi::class) ExperimentalFlags.useHwMaskingForNpu,
          @OptIn(ExperimentalApi::class) ExperimentalFlags.useHwCacheUpdateForNpu,
          @OptIn(ExperimentalApi::class) ExperimentalFlags.useHwPleForNpu,
          @OptIn(ExperimentalApi::class) ExperimentalFlags.visionWarmup,
        )
    }
  }

  /**
   * Closes the engine and releases the native LiteRT-LM engine's resources.
   *
   * Close all the sessions created from the engine, and their clones, first: the engine doesn't
   * close them, and throws [IllegalStateException] if one is still open. A session closed while a
   * stream was running releases its native resources when the stream ends, so this waits for that
   * before deleting the native engine.
   *
   * @throws IllegalStateException if the engine is not initialized or has open sessions.
   */
  override fun close() {
    synchronized(lock) {
      checkInitialized()
      // Sessions can still be cloned from a session that is being closed, so this checks again the
      // sessions registered while it waits, until all the native sessions are deleted.
      while (sessions.isNotEmpty()) {
        // Not toList(), which can fail if a session unregisters itself while it copies the set.
        val sessionsToDelete = ArrayList(sessions)
        // FAILED_PRECONDITION: the sessions must be closed first.
        checkState(sessionsToDelete.all { it.isClosed }) {
          "Engine has open sessions. Close them before closing the engine."
        }
        // Sessions closed during a stream release their native resources when the stream ends.
        for (session in sessionsToDelete) {
          session.awaitNativeSessionDeleted()
        }
      }

      // Using !! is okay. Checked initialization already.
      LiteRtLmJni.nativeDeleteEngine(handle!!)
      handle = null // Reset the handle to indicate the engine is released.
    }
  }

  /**
   * Creates a new [Conversation] from the initialized engine.
   *
   * @param conversationConfig The configuration for the conversation.
   * @return A new [Conversation] instance.
   * @throws IllegalStateException
   */
  fun createConversation(
    conversationConfig: ConversationConfig = ConversationConfig()
  ): Conversation {
    synchronized(lock) {
      checkInitialized()

      val toolManager = ToolManager(conversationConfig.tools)
      val messagesJson: JsonArray =
        JsonArray().apply {
          conversationConfig.systemInstruction?.let { this.add(Message(Role.SYSTEM, it).toJson()) }

          for (message in conversationConfig.initialMessages) {
            this.add(message.toJson())
          }
        }

      // Convert the channels to a JSON array, if provided.
      // If `channels` is null, the `Conversation` uses the default from the
      // `LlmMetadata` or the model type.
      // If channels is empty, channels will be disabled.
      val channelsJson: JsonArray? =
        conversationConfig.channels?.let { channels ->
          JsonArray().apply {
            for (channel in channels) {
              this.add(channel.toJson())
            }
          }
        }

      @OptIn(ExperimentalApi::class) // opt-in experimental flags
      // Keep backward compatibility with deprecated ExperimentalFlags.overwritePromptTemplate and
      // ConversationConfig.enableSpeculativeDecoding; these fallbacks will be removed when the
      // deprecated properties are deleted.
      @Suppress("DEPRECATION")
      return Conversation(
        LiteRtLmJni.nativeCreateConversation(
          handle!!, // Using !! is okay. Checked initialization already.
          conversationConfig.samplerConfig,
          messagesJson.toString(),
          toolManager.getToolsDescription().toString(),
          channelsJson?.toString(),
          conversationConfig.extraContext.toJsonObject().toString(),
          ExperimentalFlags.enableConversationConstrainedDecoding,
          ExperimentalFlags.filterChannelContentFromKvCache,
          conversationConfig.chatTemplate ?: ExperimentalFlags.overwritePromptTemplate,
          conversationConfig.loraConfig?.loraPath,
          conversationConfig.loraConfig?.audioLoraPath,
          conversationConfig.prefillPrefaceOnInit,
          conversationConfig.maxOutputToken ?: -1,
          conversationConfig.thinkingConfig,
          conversationConfig.enableResponseFormat,
          conversationConfig.enableSpeculativeDecoding,
          conversationConfig.speculativeDecodingConfig?.mode?.value,
          conversationConfig.speculativeDecodingConfig?.lenience,
        ),
        toolManager,
        conversationConfig.automaticToolCalling,
        conversationConfig.enableResponseFormat,
      )
    }
  }

  /**
   * Creates a new [Session] from the initialized engine.
   *
   * The session must be closed before the engine.
   *
   * @param sessionConfig The configuration for the session.
   * @return A new [Session] instance.
   * @throws IllegalStateException if the engine is not initialized.
   */
  fun createSession(sessionConfig: SessionConfig = SessionConfig()): Session {
    synchronized(lock) {
      checkInitialized()

      // Using !! is okay. Checked initialization already.
      // Keep backward compatibility with deprecated SessionConfig.enableSpeculativeDecoding.
      @Suppress("DEPRECATION")
      val sessionHandle =
        LiteRtLmJni.nativeCreateSession(
          handle!!,
          sessionConfig.samplerConfig,
          sessionConfig.loraConfig?.loraPath,
          sessionConfig.loraConfig?.audioLoraPath,
          sessionConfig.enableSpeculativeDecoding,
          sessionConfig.speculativeDecodingConfig?.mode?.value,
          sessionConfig.speculativeDecodingConfig?.lenience,
          sessionConfig.maxOutputTokens,
          sessionConfig.applyPromptTemplate,
        )
      return Session(sessionHandle, this).also { registerSession(it) }
    }
  }

  /** Registers [session], created from the engine, until its native session is deleted. */
  internal fun registerSession(session: Session) {
    sessions.add(session)
  }

  /** Unregisters [session], whose native session is deleted. */
  internal fun unregisterSession(session: Session) {
    sessions.remove(session)
  }

  /** Throws [IllegalStateException] if the engine is not initialized. */
  private fun checkInitialized() {
    // FAILED_PRECONDITION: the engine is used before initialize() or after close().
    checkState(isInitialized()) { "Engine is not initialized." }
  }

  companion object {
    /**
     * Sets the minimum log severity for the native libraries. This affects global logging for all
     * engine instances. If not set, it uses the native libraries' default.
     */
    fun setNativeMinLogSeverity(level: LogSeverity) {
      LiteRtLmJni.nativeSetMinLogSeverity(level.severity)
    }
  }
}

enum class LogSeverity(val severity: Int) {
  VERBOSE(0),
  DEBUG(1),
  INFO(2),
  WARNING(3),
  ERROR(4),
  FATAL(5),
  INFINITY(1000),
}
