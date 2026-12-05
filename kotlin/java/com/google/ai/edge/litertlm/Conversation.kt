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
import com.google.gson.JsonObject
import com.google.gson.JsonParser
import java.util.concurrent.CancellationException
import java.util.concurrent.atomic.AtomicBoolean
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow

/**
 * Represents a conversation with the LiteRT-LM model.
 *
 * Example usage:
 * ```kotlin
 * // Assuming 'engine' is an instance of LiteRtLm
 * val conversation = engine.createConversation()
 *
 * // Send a message and get the response.
 * val response = conversation.sendMessage("Hello world")
 *
 * // How the turn ended, e.g. its finish reason and executor stats.
 * println(response.finishReason)
 *
 * // Stream the response chunks of a message as a Kotlin Flow. The last message has no content and
 * // says how the turn ended.
 * conversation.sendMessageStream("Hello world").collect { print(it) }
 *
 * // Stream the response chunks of a message to a callback.
 * conversation.sendMessageStream(
 *   "Hello world",
 *   object : MessageCallback {
 *     override fun onMessage(message: Message) {
 *       print(message) // Handle the streaming response
 *     }
 *
 *     override fun onDone() {
 *       // Done
 *     }
 *
 *     override fun onError(error: Throwable) {
 *       // Handle any errors
 *     }
 *   },
 * )
 *
 * // Close the conversation at the end to free the underlying native resource.
 * conversation.close()
 * ```
 *
 * This class is AutoCloseable, so you can use `use` block to ensure resources are released.
 *
 * @property handle The native handle to the conversation object.
 * @property toolManager The ToolManager instance to use for this conversation.
 * @property automaticToolCalling Whether to enable automatic tool calling.
 */
class Conversation(
  private val handle: Long,
  val toolManager: ToolManager = ToolManager(),
  val automaticToolCalling: Boolean = true,
  val enableResponseFormat: Boolean = false,
) : AutoCloseable {
  private val _isAlive = AtomicBoolean(true)

  /** Whether the conversation is alive and ready to be used, */
  val isAlive: Boolean
    get() = _isAlive.get()

  private fun resolveResponseFormat(
    currentMessageJson: JsonObject,
    responseFormat: ResponseFormat?,
  ): ResponseFormat? {
    if (responseFormat == null) return null
    val isToolResponse = currentMessageJson.get("role")?.asString == "tool"
    if (automaticToolCalling && toolManager.getToolsDescription().size() > 0 && !isToolResponse) {
      return null
    }
    return responseFormat
  }

  /**
   * Sends a message to the model and returns the response. This is a synchronous call.
   *
   * This method handles potential tool calls returned by the model. If a tool call is detected, the
   * corresponding tool is executed, and the result is sent back to the model. This process is
   * repeated until the model returns a final response without tool calls, up to
   * [RECURRING_TOOL_CALL_LIMIT] times.
   *
   * @param message The message to send to the model.
   * @param extraContext Optional context used for prompt template rendering.
   * @param repetitionPenaltyConfig Optional configuration for repetition penalty.
   * @param noRepeatNgramConfig Optional configuration for no repeat ngram.
   * @param suppressTokensConfig Optional configuration for suppressing specific tokens.
   * @param maxOutputToken Optional override for the maximum number of output tokens per decode
   *   step. For thinking models, both thinking (reasoning) tokens and the final response tokens
   *   count towards this limit.
   * @param thinkingConfig Optional configuration for thinking/reasoning generation.
   * @param toolChoice Optional choice of whether and which tools the model may call for this
   *   message. It is only used if the conversation has tools and was created with
   *   [ExperimentalFlags.enableConversationConstrainedDecoding] set to true.
   * @return The model's response message. Its [Message.finishReason] and [Message.executorStats]
   *   say how the turn ended.
   * @throws IllegalStateException if the conversation is not alive, if the native layer returns an
   *   invalid response, or if the tool call limit is exceeded.
   * @throws LiteRtLmJniException if an error occurs during the native call.
   */
  @JvmOverloads
  fun sendMessage(
    message: Message,
    extraContext: Map<String, Any> = emptyMap(),
    repetitionPenaltyConfig: RepetitionPenaltyConfig? = null,
    noRepeatNgramConfig: NoRepeatNgramConfig? = null,
    suppressTokensConfig: SuppressTokensConfig? = null,
    maxOutputToken: Int? = null,
    thinkingConfig: ThinkingConfig? = null,
    responseFormat: ResponseFormat? = null,
    toolChoice: ToolChoice? = null,
  ): Message {
    if (responseFormat != null && !enableResponseFormat) {
      throw IllegalArgumentException(
        "response_format cannot be used unless enableResponseFormat=True was passed to ConversationConfig."
      )
    }
    checkIsAlive()

    var currentMessageJson = message.toJson()
    val extraContextJsonString = extraContext.toJsonObject().toString()
    val visualTokenBudget = @OptIn(ExperimentalApi::class) ExperimentalFlags.visualTokenBudget

    for (i in 0..<RECURRING_TOOL_CALL_LIMIT) {
      val activeResponseFormat = resolveResponseFormat(currentMessageJson, responseFormat)
      // The tool choice applies to the first message only, to avoid endless recursive tool calls
      // (e.g. with ToolChoice.Required). For finer control, disable automatic tool calling.
      val activeToolChoice = if (i == 0) toolChoice else null
      val responseJsonString =
        LiteRtLmJni.nativeSendMessage(
          handle,
          currentMessageJson.toString(),
          extraContextJsonString,
          visualTokenBudget,
          repetitionPenaltyConfig,
          noRepeatNgramConfig,
          suppressTokensConfig?.suppressTokens?.toIntArray(),
          maxOutputToken ?: -1,
          if (i == 0) thinkingConfig else null,
          activeResponseFormat?.type?.value ?: 0,
          activeResponseFormat?.schemaOrPattern,
          activeToolChoice.toNativeType(),
          activeToolChoice.toNativeNames(),
        )

      val responseJsonObject = JsonParser.parseString(responseJsonString).asJsonObject

      if (responseJsonObject.has("tool_calls")) {
        if (!automaticToolCalling) {
          return jsonToMessage(responseJsonObject)
        }
        currentMessageJson = handleToolCalls(responseJsonObject.getAsJsonArray("tool_calls"))
        // Loop back to send the tool response
      } else if (responseJsonObject.has("content")) {
        return jsonToMessage(responseJsonObject)
      } else {
        throw IllegalStateException("Invalid response from native layer: $responseJsonString")
      }
    }
    throw IllegalStateException("Exceeded recurring tool call limit of $RECURRING_TOOL_CALL_LIMIT")
  }

  /**
   * Sends a list of contents to the model and returns the response. This is a synchronous call.
   *
   * This method handles potential tool calls returned by the model. If a tool call is detected, the
   * corresponding tool is executed, and the result is sent back to the model. This process is
   * repeated until the model returns a final response without tool calls, up to
   * [RECURRING_TOOL_CALL_LIMIT] times.
   *
   * @param contents The list of contents to send to the model.
   * @param extraContext Optional context used for prompt template rendering.
   * @param repetitionPenaltyConfig Optional configuration for repetition penalty.
   * @param noRepeatNgramConfig Optional configuration for no repeat ngram.
   * @param suppressTokensConfig Optional configuration for suppressing specific tokens.
   * @param maxOutputToken Optional override for the maximum number of output tokens per decode
   *   step. For thinking models, both thinking (reasoning) tokens and the final response tokens
   *   count towards this limit.
   * @param thinkingConfig Optional configuration for thinking/reasoning generation.
   * @param toolChoice Optional choice of whether and which tools the model may call for this
   *   message. It is only used if the conversation has tools and was created with
   *   [ExperimentalFlags.enableConversationConstrainedDecoding] set to true.
   * @return The model's response message. Its [Message.finishReason] and [Message.executorStats]
   *   say how the turn ended.
   * @throws IllegalStateException if the conversation is not alive, if the native layer returns an
   *   invalid response, or if the tool call limit is exceeded.
   * @throws LiteRtLmJniException if an error occurs during the native call.
   */
  @JvmOverloads
  fun sendMessage(
    contents: Contents,
    extraContext: Map<String, Any> = emptyMap(),
    repetitionPenaltyConfig: RepetitionPenaltyConfig? = null,
    noRepeatNgramConfig: NoRepeatNgramConfig? = null,
    suppressTokensConfig: SuppressTokensConfig? = null,
    maxOutputToken: Int? = null,
    thinkingConfig: ThinkingConfig? = null,
    responseFormat: ResponseFormat? = null,
    toolChoice: ToolChoice? = null,
  ): Message {
    return sendMessage(
      Message.user(contents),
      extraContext,
      repetitionPenaltyConfig,
      noRepeatNgramConfig,
      suppressTokensConfig,
      maxOutputToken,
      thinkingConfig,
      responseFormat,
      toolChoice,
    )
  }

  /**
   * Sends a text to the model and returns the response. This is a synchronous call.
   *
   * This method handles potential tool calls returned by the model. If a tool call is detected, the
   * corresponding tool is executed, and the result is sent back to the model. This process is
   * repeated until the model returns a final response without tool calls, up to
   * [RECURRING_TOOL_CALL_LIMIT] times.
   *
   * @param text The text to send to the model.
   * @param extraContext Optional context used for prompt template rendering.
   * @param repetitionPenaltyConfig Optional configuration for repetition penalty.
   * @param noRepeatNgramConfig Optional configuration for no repeat ngram.
   * @param suppressTokensConfig Optional configuration for suppressing specific tokens.
   * @param maxOutputToken Optional override for the maximum number of output tokens per decode
   *   step. For thinking models, both thinking (reasoning) tokens and the final response tokens
   *   count towards this limit.
   * @param thinkingConfig Optional configuration for thinking/reasoning generation.
   * @param toolChoice Optional choice of whether and which tools the model may call for this
   *   message. It is only used if the conversation has tools and was created with
   *   [ExperimentalFlags.enableConversationConstrainedDecoding] set to true.
   * @return The model's response message. Its [Message.finishReason] and [Message.executorStats]
   *   say how the turn ended.
   * @throws IllegalStateException if the conversation is not alive, if the native layer returns an
   *   invalid response, or if the tool call limit is exceeded.
   * @throws LiteRtLmJniException if an error occurs during the native call.
   */
  @JvmOverloads
  fun sendMessage(
    text: String,
    extraContext: Map<String, Any> = emptyMap(),
    repetitionPenaltyConfig: RepetitionPenaltyConfig? = null,
    noRepeatNgramConfig: NoRepeatNgramConfig? = null,
    suppressTokensConfig: SuppressTokensConfig? = null,
    maxOutputToken: Int? = null,
    thinkingConfig: ThinkingConfig? = null,
    responseFormat: ResponseFormat? = null,
    toolChoice: ToolChoice? = null,
  ): Message =
    sendMessage(
      Contents.of(text),
      extraContext,
      repetitionPenaltyConfig,
      noRepeatNgramConfig,
      suppressTokensConfig,
      maxOutputToken,
      thinkingConfig,
      responseFormat,
      toolChoice,
    )

  /**
   * Sends a message to the model and streams the response to a callback.
   *
   * This method handles potential tool calls returned by the model. If a tool call is detected, the
   * corresponding tool is executed, and the result is sent back to the model. This process is
   * repeated until the model returns a final response without tool calls, up to
   * [RECURRING_TOOL_CALL_LIMIT] times.
   *
   * @param message The message to send to the model.
   * @param callback The callback to receive the streaming responses.
   * @param extraContext Optional context used for prompt template rendering.
   * @param repetitionPenaltyConfig Optional configuration for repetition penalty.
   * @param noRepeatNgramConfig Optional configuration for no repeat ngram.
   * @param suppressTokensConfig Optional configuration for suppressing specific tokens.
   * @param maxOutputToken Optional override for the maximum number of output tokens per decode
   *   step. For thinking models, both thinking (reasoning) tokens and the final response tokens
   *   count towards this limit.
   * @param thinkingConfig Optional configuration for thinking/reasoning generation.
   * @param toolChoice Optional choice of whether and which tools the model may call for this
   *   message. It is only used if the conversation has tools and was created with
   *   [ExperimentalFlags.enableConversationConstrainedDecoding] set to true.
   * @throws IllegalStateException if the conversation has already been closed or the content is
   *   empty.
   */
  @JvmOverloads
  fun sendMessageStream(
    message: Message,
    callback: MessageCallback,
    extraContext: Map<String, Any> = emptyMap(),
    repetitionPenaltyConfig: RepetitionPenaltyConfig? = null,
    noRepeatNgramConfig: NoRepeatNgramConfig? = null,
    suppressTokensConfig: SuppressTokensConfig? = null,
    maxOutputToken: Int? = null,
    thinkingConfig: ThinkingConfig? = null,
    responseFormat: ResponseFormat? = null,
    toolChoice: ToolChoice? = null,
  ) {
    if (responseFormat != null && !enableResponseFormat) {
      throw IllegalArgumentException(
        "response_format cannot be used unless enableResponseFormat=True was passed to ConversationConfig."
      )
    }
    checkIsAlive()

    val extraContextJsonString = extraContext.toJsonObject().toString()
    val visualTokenBudget = @OptIn(ExperimentalApi::class) ExperimentalFlags.visualTokenBudget
    val currentMessageJson = message.toJson()
    val activeResponseFormat = resolveResponseFormat(currentMessageJson, responseFormat)

    val jniCallback =
      JniMessageCallbackImpl(
        callback,
        repetitionPenaltyConfig,
        noRepeatNgramConfig,
        suppressTokensConfig,
        maxOutputToken,
        responseFormat,
        extraContextJsonString,
        thinkingConfig,
      )
    LiteRtLmJni.nativeSendMessageAsync(
      handle,
      currentMessageJson.toString(),
      extraContextJsonString,
      jniCallback,
      visualTokenBudget,
      repetitionPenaltyConfig,
      noRepeatNgramConfig,
      suppressTokensConfig?.suppressTokens?.toIntArray(),
      maxOutputToken ?: -1,
      thinkingConfig,
      activeResponseFormat?.type?.value ?: 0,
      activeResponseFormat?.schemaOrPattern,
      toolChoice.toNativeType(),
      toolChoice.toNativeNames(),
    )
  }

  /**
   * Sends a list of contents to the model and streams the response to a callback.
   *
   * This method handles potential tool calls returned by the model. If a tool call is detected, the
   * corresponding tool is executed, and the result is sent back to the model. This process is
   * repeated until the model returns a final response without tool calls, up to
   * [RECURRING_TOOL_CALL_LIMIT] times.
   *
   * @param contents The list of contents to send to the model.
   * @param callback The callback to receive the streaming responses.
   * @param extraContext Optional context used for prompt template rendering.
   * @param repetitionPenaltyConfig Optional configuration for repetition penalty.
   * @param noRepeatNgramConfig Optional configuration for no repeat ngram.
   * @param suppressTokensConfig Optional configuration for suppressing specific tokens.
   * @param maxOutputToken Optional override for the maximum number of output tokens per decode
   *   step. For thinking models, both thinking (reasoning) tokens and the final response tokens
   *   count towards this limit.
   * @param thinkingConfig Optional configuration for thinking/reasoning generation.
   * @param toolChoice Optional choice of whether and which tools the model may call for this
   *   message. It is only used if the conversation has tools and was created with
   *   [ExperimentalFlags.enableConversationConstrainedDecoding] set to true.
   * @throws IllegalStateException if the conversation has already been closed or the content is
   *   empty.
   */
  @JvmOverloads
  fun sendMessageStream(
    contents: Contents,
    callback: MessageCallback,
    extraContext: Map<String, Any> = emptyMap(),
    repetitionPenaltyConfig: RepetitionPenaltyConfig? = null,
    noRepeatNgramConfig: NoRepeatNgramConfig? = null,
    suppressTokensConfig: SuppressTokensConfig? = null,
    maxOutputToken: Int? = null,
    thinkingConfig: ThinkingConfig? = null,
    responseFormat: ResponseFormat? = null,
    toolChoice: ToolChoice? = null,
  ) {
    sendMessageStream(
      Message.user(contents),
      callback,
      extraContext,
      repetitionPenaltyConfig,
      noRepeatNgramConfig,
      suppressTokensConfig,
      maxOutputToken,
      thinkingConfig,
      responseFormat,
      toolChoice,
    )
  }

  /**
   * Sends a text to the model and streams the response to a callback.
   *
   * This method handles potential tool calls returned by the model. If a tool call is detected, the
   * corresponding tool is executed, and the result is sent back to the model. This process is
   * repeated until the model returns a final response without tool calls, up to
   * [RECURRING_TOOL_CALL_LIMIT] times.
   *
   * @param text The text to send to the model.
   * @param callback The callback to receive the streaming responses.
   * @param extraContext Optional context used for prompt template rendering.
   * @param repetitionPenaltyConfig Optional configuration for repetition penalty.
   * @param noRepeatNgramConfig Optional configuration for no repeat ngram.
   * @param suppressTokensConfig Optional configuration for suppressing specific tokens.
   * @param maxOutputToken Optional override for the maximum number of output tokens per decode
   *   step. For thinking models, both thinking (reasoning) tokens and the final response tokens
   *   count towards this limit.
   * @param thinkingConfig Optional configuration for thinking/reasoning generation.
   * @param toolChoice Optional choice of whether and which tools the model may call for this
   *   message. It is only used if the conversation has tools and was created with
   *   [ExperimentalFlags.enableConversationConstrainedDecoding] set to true.
   * @throws IllegalStateException if the conversation has already been closed or the content is
   *   empty.
   */
  @JvmOverloads
  fun sendMessageStream(
    text: String,
    callback: MessageCallback,
    extraContext: Map<String, Any> = emptyMap(),
    repetitionPenaltyConfig: RepetitionPenaltyConfig? = null,
    noRepeatNgramConfig: NoRepeatNgramConfig? = null,
    suppressTokensConfig: SuppressTokensConfig? = null,
    maxOutputToken: Int? = null,
    thinkingConfig: ThinkingConfig? = null,
    responseFormat: ResponseFormat? = null,
    toolChoice: ToolChoice? = null,
  ) {
    sendMessageStream(
      Contents.of(text),
      callback,
      extraContext,
      repetitionPenaltyConfig,
      noRepeatNgramConfig,
      suppressTokensConfig,
      maxOutputToken,
      thinkingConfig,
      responseFormat,
      toolChoice,
    )
  }

  /**
   * Sends a message to the model and streams the response as a [Flow].
   *
   * This method handles potential tool calls returned by the model. If a tool call is detected, the
   * corresponding tool is executed, and the result is sent back to the model. This process is
   * repeated until the model returns a final response without tool calls, up to
   * [RECURRING_TOOL_CALL_LIMIT] times.
   *
   * @param message The message to send to the model.
   * @param extraContext Optional context used for prompt template rendering.
   * @param repetitionPenaltyConfig Optional configuration for repetition penalty.
   * @param noRepeatNgramConfig Optional configuration for no repeat ngram.
   * @param suppressTokensConfig Optional configuration for suppressing specific tokens.
   * @param maxOutputToken Optional override for the maximum number of output tokens per decode
   *   step.
   * @param thinkingConfig Optional configuration for thinking/reasoning generation.
   * @param toolChoice Optional choice of whether and which tools the model may call for this
   *   message. It is only used if the conversation has tools and was created with
   *   [ExperimentalFlags.enableConversationConstrainedDecoding] set to true.
   * @return A Flow of messages representing the model's response. The last message has no content
   *   and says how the turn ended, see [Message.finishReason].
   * @throws IllegalStateException if the conversation has already been closed or the content is
   *   empty.
   */
  @JvmOverloads
  fun sendMessageStream(
    message: Message,
    extraContext: Map<String, Any> = emptyMap(),
    repetitionPenaltyConfig: RepetitionPenaltyConfig? = null,
    noRepeatNgramConfig: NoRepeatNgramConfig? = null,
    suppressTokensConfig: SuppressTokensConfig? = null,
    maxOutputToken: Int? = null,
    thinkingConfig: ThinkingConfig? = null,
    responseFormat: ResponseFormat? = null,
    toolChoice: ToolChoice? = null,
  ): Flow<Message> = callbackFlow {
    sendMessageStream(
      message,
      object : MessageCallback {
        override fun onMessage(message: Message) {
          val unused = trySend(message)
        }

        override fun onDone() {
          close()
        }

        override fun onError(throwable: Throwable) {
          close(throwable)
        }
      },
      extraContext,
      repetitionPenaltyConfig,
      noRepeatNgramConfig,
      suppressTokensConfig,
      maxOutputToken,
      thinkingConfig,
      responseFormat,
      toolChoice,
    )
    awaitClose {}
  }

  /**
   * Sends a list of contents to the model and streams the response as a [Flow].
   *
   * This method handles potential tool calls returned by the model. If a tool call is detected, the
   * corresponding tool is executed, and the result is sent back to the model. This process is
   * repeated until the model returns a final response without tool calls, up to
   * [RECURRING_TOOL_CALL_LIMIT] times.
   *
   * @param contents The list of contents to send to the model.
   * @param extraContext Optional context used for prompt template rendering.
   * @param repetitionPenaltyConfig Optional configuration for repetition penalty.
   * @param noRepeatNgramConfig Optional configuration for no repeat ngram.
   * @param suppressTokensConfig Optional configuration for suppressing specific tokens.
   * @param maxOutputToken Optional override for the maximum number of output tokens per decode
   *   step.
   * @param thinkingConfig Optional configuration for thinking/reasoning generation.
   * @param toolChoice Optional choice of whether and which tools the model may call for this
   *   message. It is only used if the conversation has tools and was created with
   *   [ExperimentalFlags.enableConversationConstrainedDecoding] set to true.
   * @return A Flow of messages representing the model's response. The last message has no content
   *   and says how the turn ended, see [Message.finishReason].
   * @throws IllegalStateException if the conversation has already been closed or the content is
   *   empty.
   */
  @JvmOverloads
  fun sendMessageStream(
    contents: Contents,
    extraContext: Map<String, Any> = emptyMap(),
    repetitionPenaltyConfig: RepetitionPenaltyConfig? = null,
    noRepeatNgramConfig: NoRepeatNgramConfig? = null,
    suppressTokensConfig: SuppressTokensConfig? = null,
    maxOutputToken: Int? = null,
    thinkingConfig: ThinkingConfig? = null,
    responseFormat: ResponseFormat? = null,
    toolChoice: ToolChoice? = null,
  ): Flow<Message> =
    sendMessageStream(
      Message.user(contents),
      extraContext,
      repetitionPenaltyConfig,
      noRepeatNgramConfig,
      suppressTokensConfig,
      maxOutputToken,
      thinkingConfig,
      responseFormat,
      toolChoice,
    )

  /**
   * Sends a text to the model and streams the response as a [Flow].
   *
   * This method handles potential tool calls returned by the model. If a tool call is detected, the
   * corresponding tool is executed, and the result is sent back to the model. This process is
   * repeated until the model returns a final response without tool calls, up to
   * [RECURRING_TOOL_CALL_LIMIT] times.
   *
   * @param text The text to send to the model.
   * @param extraContext Optional context used for prompt template rendering.
   * @param repetitionPenaltyConfig Optional configuration for repetition penalty.
   * @param noRepeatNgramConfig Optional configuration for no repeat ngram.
   * @param suppressTokensConfig Optional configuration for suppressing specific tokens.
   * @param maxOutputToken Optional override for the maximum number of output tokens per decode
   *   step.
   * @param thinkingConfig Optional configuration for thinking/reasoning generation.
   * @param toolChoice Optional choice of whether and which tools the model may call for this
   *   message. It is only used if the conversation has tools and was created with
   *   [ExperimentalFlags.enableConversationConstrainedDecoding] set to true.
   * @return A Flow of messages representing the model's response. The last message has no content
   *   and says how the turn ended, see [Message.finishReason].
   * @throws IllegalStateException if the conversation has already been closed or the content is
   *   empty.
   */
  @JvmOverloads
  fun sendMessageStream(
    text: String,
    extraContext: Map<String, Any> = emptyMap(),
    repetitionPenaltyConfig: RepetitionPenaltyConfig? = null,
    noRepeatNgramConfig: NoRepeatNgramConfig? = null,
    suppressTokensConfig: SuppressTokensConfig? = null,
    maxOutputToken: Int? = null,
    thinkingConfig: ThinkingConfig? = null,
    responseFormat: ResponseFormat? = null,
    toolChoice: ToolChoice? = null,
  ): Flow<Message> =
    sendMessageStream(
      Contents.of(text),
      extraContext,
      repetitionPenaltyConfig,
      noRepeatNgramConfig,
      suppressTokensConfig,
      maxOutputToken,
      thinkingConfig,
      responseFormat,
      toolChoice,
    )

  /**
   * Sends a message to the model and streams the response to a callback.
   *
   * Deprecated: use [sendMessageStream] instead, which has the same parameters and behavior.
   */
  @Deprecated(
    message = "Use sendMessageStream instead.",
    replaceWith =
      ReplaceWith(
        "sendMessageStream(message, callback, extraContext, " +
          "repetitionPenaltyConfig, noRepeatNgramConfig, suppressTokensConfig, " +
          "maxOutputToken, thinkingConfig, responseFormat, toolChoice)"
      ),
  )
  @JvmOverloads
  fun sendMessageAsync(
    message: Message,
    callback: MessageCallback,
    extraContext: Map<String, Any> = emptyMap(),
    repetitionPenaltyConfig: RepetitionPenaltyConfig? = null,
    noRepeatNgramConfig: NoRepeatNgramConfig? = null,
    suppressTokensConfig: SuppressTokensConfig? = null,
    maxOutputToken: Int? = null,
    thinkingConfig: ThinkingConfig? = null,
    responseFormat: ResponseFormat? = null,
    toolChoice: ToolChoice? = null,
  ) {
    sendMessageStream(
      message,
      callback,
      extraContext,
      repetitionPenaltyConfig,
      noRepeatNgramConfig,
      suppressTokensConfig,
      maxOutputToken,
      thinkingConfig,
      responseFormat,
      toolChoice,
    )
  }

  /**
   * Sends a list of contents to the model and streams the response to a callback.
   *
   * Deprecated: use [sendMessageStream] instead, which has the same parameters and behavior.
   */
  @Deprecated(
    message = "Use sendMessageStream instead.",
    replaceWith =
      ReplaceWith(
        "sendMessageStream(contents, callback, extraContext, " +
          "repetitionPenaltyConfig, noRepeatNgramConfig, suppressTokensConfig, " +
          "maxOutputToken, thinkingConfig, responseFormat, toolChoice)"
      ),
  )
  @JvmOverloads
  fun sendMessageAsync(
    contents: Contents,
    callback: MessageCallback,
    extraContext: Map<String, Any> = emptyMap(),
    repetitionPenaltyConfig: RepetitionPenaltyConfig? = null,
    noRepeatNgramConfig: NoRepeatNgramConfig? = null,
    suppressTokensConfig: SuppressTokensConfig? = null,
    maxOutputToken: Int? = null,
    thinkingConfig: ThinkingConfig? = null,
    responseFormat: ResponseFormat? = null,
    toolChoice: ToolChoice? = null,
  ) {
    sendMessageStream(
      contents,
      callback,
      extraContext,
      repetitionPenaltyConfig,
      noRepeatNgramConfig,
      suppressTokensConfig,
      maxOutputToken,
      thinkingConfig,
      responseFormat,
      toolChoice,
    )
  }

  /**
   * Sends a text to the model and streams the response to a callback.
   *
   * Deprecated: use [sendMessageStream] instead, which has the same parameters and behavior.
   */
  @Deprecated(
    message = "Use sendMessageStream instead.",
    replaceWith =
      ReplaceWith(
        "sendMessageStream(text, callback, extraContext, " +
          "repetitionPenaltyConfig, noRepeatNgramConfig, suppressTokensConfig, " +
          "maxOutputToken, thinkingConfig, responseFormat, toolChoice)"
      ),
  )
  @JvmOverloads
  fun sendMessageAsync(
    text: String,
    callback: MessageCallback,
    extraContext: Map<String, Any> = emptyMap(),
    repetitionPenaltyConfig: RepetitionPenaltyConfig? = null,
    noRepeatNgramConfig: NoRepeatNgramConfig? = null,
    suppressTokensConfig: SuppressTokensConfig? = null,
    maxOutputToken: Int? = null,
    thinkingConfig: ThinkingConfig? = null,
    responseFormat: ResponseFormat? = null,
    toolChoice: ToolChoice? = null,
  ) {
    sendMessageStream(
      text,
      callback,
      extraContext,
      repetitionPenaltyConfig,
      noRepeatNgramConfig,
      suppressTokensConfig,
      maxOutputToken,
      thinkingConfig,
      responseFormat,
      toolChoice,
    )
  }

  /**
   * Sends a message to the model and streams the response as a [Flow].
   *
   * Deprecated: use [sendMessageStream] instead, which has the same parameters and behavior.
   */
  @Deprecated(
    message = "Use sendMessageStream instead.",
    replaceWith =
      ReplaceWith(
        "sendMessageStream(message, extraContext, repetitionPenaltyConfig, " +
          "noRepeatNgramConfig, suppressTokensConfig, maxOutputToken, " +
          "thinkingConfig, responseFormat, toolChoice)"
      ),
  )
  @JvmOverloads
  fun sendMessageAsync(
    message: Message,
    extraContext: Map<String, Any> = emptyMap(),
    repetitionPenaltyConfig: RepetitionPenaltyConfig? = null,
    noRepeatNgramConfig: NoRepeatNgramConfig? = null,
    suppressTokensConfig: SuppressTokensConfig? = null,
    maxOutputToken: Int? = null,
    thinkingConfig: ThinkingConfig? = null,
    responseFormat: ResponseFormat? = null,
    toolChoice: ToolChoice? = null,
  ): Flow<Message> =
    sendMessageStream(
      message,
      extraContext,
      repetitionPenaltyConfig,
      noRepeatNgramConfig,
      suppressTokensConfig,
      maxOutputToken,
      thinkingConfig,
      responseFormat,
      toolChoice,
    )

  /**
   * Sends a list of contents to the model and streams the response as a [Flow].
   *
   * Deprecated: use [sendMessageStream] instead, which has the same parameters and behavior.
   */
  @Deprecated(
    message = "Use sendMessageStream instead.",
    replaceWith =
      ReplaceWith(
        "sendMessageStream(contents, extraContext, repetitionPenaltyConfig, " +
          "noRepeatNgramConfig, suppressTokensConfig, maxOutputToken, " +
          "thinkingConfig, responseFormat, toolChoice)"
      ),
  )
  @JvmOverloads
  fun sendMessageAsync(
    contents: Contents,
    extraContext: Map<String, Any> = emptyMap(),
    repetitionPenaltyConfig: RepetitionPenaltyConfig? = null,
    noRepeatNgramConfig: NoRepeatNgramConfig? = null,
    suppressTokensConfig: SuppressTokensConfig? = null,
    maxOutputToken: Int? = null,
    thinkingConfig: ThinkingConfig? = null,
    responseFormat: ResponseFormat? = null,
    toolChoice: ToolChoice? = null,
  ): Flow<Message> =
    sendMessageStream(
      contents,
      extraContext,
      repetitionPenaltyConfig,
      noRepeatNgramConfig,
      suppressTokensConfig,
      maxOutputToken,
      thinkingConfig,
      responseFormat,
      toolChoice,
    )

  /**
   * Sends a text to the model and streams the response as a [Flow].
   *
   * Deprecated: use [sendMessageStream] instead, which has the same parameters and behavior.
   */
  @Deprecated(
    message = "Use sendMessageStream instead.",
    replaceWith =
      ReplaceWith(
        "sendMessageStream(text, extraContext, repetitionPenaltyConfig, " +
          "noRepeatNgramConfig, suppressTokensConfig, maxOutputToken, " +
          "thinkingConfig, responseFormat, toolChoice)"
      ),
  )
  @JvmOverloads
  fun sendMessageAsync(
    text: String,
    extraContext: Map<String, Any> = emptyMap(),
    repetitionPenaltyConfig: RepetitionPenaltyConfig? = null,
    noRepeatNgramConfig: NoRepeatNgramConfig? = null,
    suppressTokensConfig: SuppressTokensConfig? = null,
    maxOutputToken: Int? = null,
    thinkingConfig: ThinkingConfig? = null,
    responseFormat: ResponseFormat? = null,
    toolChoice: ToolChoice? = null,
  ): Flow<Message> =
    sendMessageStream(
      text,
      extraContext,
      repetitionPenaltyConfig,
      noRepeatNgramConfig,
      suppressTokensConfig,
      maxOutputToken,
      thinkingConfig,
      responseFormat,
      toolChoice,
    )

  private fun handleToolCalls(toolCallsJSONArray: JsonArray): JsonObject {
    val toolResponsesJSONArray = JsonArray()

    for (toolCallElement in toolCallsJSONArray) {
      val toolCallJSONObject = toolCallElement.asJsonObject
      if (!toolCallJSONObject.has("function")) {
        continue
      }
      val functionJSONObject = toolCallJSONObject.getAsJsonObject("function")
      val functionName = functionJSONObject.get("name").asString
      val arguments = functionJSONObject.getAsJsonObject("arguments")

      val result = toolManager.execute(functionName, arguments)
      val toolResponseJSONObject =
        JsonObject().apply {
          addProperty("type", "tool_response")
          addProperty("name", functionName)
          add("response", result)
        }
      toolResponsesJSONArray.add(toolResponseJSONObject)
    }
    return JsonObject().apply {
      addProperty("role", "tool")
      add("content", toolResponsesJSONArray)
    }
  }

  // Internal for testing.
  internal inner class JniMessageCallbackImpl(
    private val callback: MessageCallback,
    private val repetitionPenaltyConfig: RepetitionPenaltyConfig? = null,
    private val noRepeatNgramConfig: NoRepeatNgramConfig? = null,
    private val suppressTokensConfig: SuppressTokensConfig? = null,
    private val maxOutputToken: Int? = null,
    private val responseFormat: ResponseFormat? = null,
    // Reused when sending tool responses, so the whole turn renders with the same context and
    // thinking settings (e.g. enable_thinking) as the original message.
    private val extraContextJsonString: String = "{}",
    private val thinkingConfig: ThinkingConfig? = null,
  ) : LiteRtLmJni.JniMessageCallback {

    /** The tool calls accumulated across all streamed chunks of the current model turn. */
    private var pendingToolCalls = JsonArray()
    private var toolCallCount = 0

    override fun onMessage(messageJsonString: String) {
      val messageJsonObject = JsonParser.parseString(messageJsonString).asJsonObject

      if (messageJsonObject.has("tool_calls")) {
        if (!automaticToolCalling) {
          callback.onMessage(jsonToMessage(messageJsonObject))
          return
        }
        pendingToolCalls.addAll(messageJsonObject.getAsJsonArray("tool_calls"))
      } else if (messageJsonObject.has("content") or messageJsonObject.has("channels")) {
        callback.onMessage(jsonToMessage(messageJsonObject))
      }
    }

    /**
     * Executes and clears the pending tool calls, returning the tool response message, or null if
     * there is none. Internal for testing.
     */
    internal fun takePendingToolResponse(): JsonObject? {
      if (pendingToolCalls.isEmpty) return null
      val toolCalls = pendingToolCalls
      pendingToolCalls = JsonArray()
      return handleToolCalls(toolCalls)
    }

    override fun onDone(endOfTurnJson: String?) {
      if (!pendingToolCalls.isEmpty) {
        if (toolCallCount >= RECURRING_TOOL_CALL_LIMIT) {
          callback.onError(
            IllegalStateException(
              "Exceeded recurring tool call limit of $RECURRING_TOOL_CALL_LIMIT"
            )
          )
          return
        }
        toolCallCount++
        // This runs on the native callback thread, so an exception thrown here would crash the
        // app. Report it to the caller instead.
        try {
          val localToolResponse = checkNotNull(takePendingToolResponse())
          val activeResponseFormat = resolveResponseFormat(localToolResponse, responseFormat)
          // If there is pending tool response message, send the message.
          LiteRtLmJni.nativeSendMessageAsync(
            handle,
            localToolResponse.toString(),
            extraContextJsonString,
            this@JniMessageCallbackImpl,
            @OptIn(ExperimentalApi::class) ExperimentalFlags.visualTokenBudget,
            repetitionPenaltyConfig,
            noRepeatNgramConfig,
            suppressTokensConfig?.suppressTokens?.toIntArray(),
            maxOutputToken ?: -1,
            thinkingConfig,
            activeResponseFormat?.type?.value ?: 0,
            activeResponseFormat?.schemaOrPattern,
            // The tool choice applies to the first message only, to avoid endless recursive tool
            // calls. For finer control, disable automatic tool calling.
            toolChoiceType = 0,
            toolChoiceNames = null,
          )
        } catch (e: Exception) {
          callback.onError(e)
        }
      } else {
        // The turn really ended, so its end-of-turn message is the last one the caller gets. The
        // end-of-turn of a tool call round is dropped above, as the turn goes on. This runs on the
        // native callback thread, so a malformed end-of-turn is dropped instead of throwing, which
        // would crash the app and skip onDone().
        val endOfTurn =
          try {
            endOfTurnJson?.let { jsonToMessage(JsonParser.parseString(it).asJsonObject) }
          } catch (_: RuntimeException) {
            null
          }
        if (endOfTurn?.finishReason != null) {
          callback.onMessage(endOfTurn)
        }
        callback.onDone()
      }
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
   * Cancels any ongoing inference process.
   *
   * If there is no ongoing inference process, it is a no-op.
   *
   * @throws IllegalStateException if the session is not alive.
   */
  // b/450903294 is a pending feature request to roll the internal state back.
  fun cancelProcess() {
    checkIsAlive()
    LiteRtLmJni.nativeConversationCancelProcess(handle)
  }

  /**
   * Gets the benchmark info for the conversation.
   *
   * @return The benchmark info.
   * @throws IllegalStateException if the conversation is not alive.
   * @throws LiteRtLmJniException if benchmark is not enabled in the engine config.
   */
  @ExperimentalApi
  fun getBenchmarkInfo(): BenchmarkInfo {
    checkIsAlive()
    return LiteRtLmJni.nativeConversationGetBenchmarkInfo(handle)
  }

  /**
   * Returns debug info for the conversation's underlying session, or `null` if debugging is
   * disabled or unsupported.
   *
   * @return The [SessionDebugInfo] for the conversation, or `null`.
   * @throws IllegalStateException if the conversation is not alive.
   */
  @ExperimentalApi
  fun getSessionDebugInfo(): SessionDebugInfo? {
    checkIsAlive()
    return LiteRtLmJni.nativeConversationGetSessionDebugInfo(handle)?.let { SessionDebugInfo(it) }
  }

  /**
   * Deletes all AI Edge Debugger captures of this conversation's underlying session
   * (`<cache_dir>/litert_lm_debugger/<session_id>/`) while keeping the conversation open for
   * subsequent turns.
   *
   * Waits for in-flight tasks of the conversation (including a background KV-cache refill) to
   * finish before deleting. Succeeds without doing anything when the debugger is not enabled for
   * the conversation. Must not be called from inside a [MessageCallback].
   *
   * @throws IllegalStateException if the conversation is not alive.
   * @throws LiteRtLmJniException if deletion fails.
   */
  @ExperimentalApi
  fun deleteDebugCaptures() {
    checkIsAlive()
    LiteRtLmJni.nativeConversationDeleteDebugCaptures(handle)
  }

  /**
   * Gets the number of tokens in the conversation KV Cache (prefill + decode).
   *
   * @return The number of tokens.
   * @throws IllegalStateException if the conversation is not alive.
   * @throws LiteRtLmJniException if an error occurs during the native call.
   */
  fun getTokenCount(): Int {
    checkIsAlive()
    return LiteRtLmJni.nativeConversationGetTokenCount(handle)
  }

  /**
   * Renders the message into a string for testing and logging.
   *
   * This function does not need to be called for actual message sending, as the [sendMessage] and
   * [sendMessageStream] functions will handle rendering internally.
   *
   * @param message The message to render.
   * @param extraContext Optional context used for prompt template rendering.
   * @return The rendered message string.
   * @throws IllegalStateException if the conversation is not alive.
   * @throws LiteRtLmJniException if an error occurs during the native call.
   */
  @ExperimentalApi
  fun renderMessageIntoString(
    message: Message,
    extraContext: Map<String, Any> = emptyMap(),
  ): String {
    checkIsAlive()
    val extraContextJsonString = extraContext.toJsonObject().toString()
    return LiteRtLmJni.nativeConversationRenderMessageIntoString(
      handle,
      message.toJson().toString(),
      extraContextJsonString,
    )
  }

  /**
   * Renders the preface into a string for testing and logging.
   *
   * @return The rendered preface string.
   * @throws IllegalStateException if the conversation is not alive.
   * @throws LiteRtLmJniException if an error occurs during the native call.
   */
  @ExperimentalApi
  fun renderPrefaceIntoString(): String {
    checkIsAlive()
    return LiteRtLmJni.nativeConversationRenderPrefaceIntoString(handle)
  }

  /**
   * Clones the current conversation into a new [Conversation] instance sharing the current history,
   * KV cache state, and configuration.
   *
   * @return A new [Conversation] instance with the cloned state.
   * @throws IllegalStateException if the conversation is not alive.
   * @throws LiteRtLmJniException if the native clone operation fails.
   */
  fun clone(): Conversation {
    checkIsAlive()
    return Conversation(
      LiteRtLmJni.nativeCloneConversation(handle),
      toolManager,
      automaticToolCalling,
      enableResponseFormat,
    )
  }

  /**
   * Closes the conversation and releases the native conversation's resources.
   *
   * @throws IllegalStateException if the conversation has already been closed.
   */
  override fun close() {
    if (_isAlive.compareAndSet(true, false)) {
      LiteRtLmJni.nativeDeleteConversation(handle)
    } else {
      throw IllegalStateException("Conversation is closed already.")
    }
  }

  /** Throws [IllegalStateException] if the conversation is not alive. */
  private fun checkIsAlive() {
    check(isAlive) { "Conversation is not alive." }
  }

  companion object {
    /**
     * The maximum number of times the model can call tools in a single turn before an error is
     * thrown.
     */
    private const val RECURRING_TOOL_CALL_LIMIT = 25

    /** Converts a message from the native layer to a [Message]. Internal for testing. */
    internal fun jsonToMessage(messageJsonObject: JsonObject): Message {
      val contents = mutableListOf<Content>()

      if (messageJsonObject.has("content")) {
        val contentsJsonArray = messageJsonObject.getAsJsonArray("content")

        for (contentElement in contentsJsonArray) {
          val contentJsonObject = contentElement.asJsonObject
          val type = contentJsonObject.get("type").asString

          if (type == "text") {
            contents.add(Content.Text(contentJsonObject.get("text").asString))
          }
        }
      }

      val toolCalls = mutableListOf<ToolCall>()
      if (messageJsonObject.has("tool_calls")) {
        val toolCallsJsonArray = messageJsonObject.getAsJsonArray("tool_calls")
        for (toolCallElement in toolCallsJsonArray) {
          val toolCallJsonObject = toolCallElement.asJsonObject
          if (toolCallJsonObject.has("function")) {
            val functionJsonObject = toolCallJsonObject.getAsJsonObject("function")
            val functionName = functionJsonObject.get("name").asString
            val arguments = functionJsonObject.getAsJsonObject("arguments")
            toolCalls.add(ToolCall(functionName, arguments.toMap()))
          }
        }
      }

      val channels = mutableMapOf<String, String>()
      if (messageJsonObject.has("channels")) {
        val channelsJsonObject = messageJsonObject.getAsJsonObject("channels")
        for (entry in channelsJsonObject.entrySet()) {
          channels[entry.key] = entry.value.asString
        }
      }

      // A null `finish_reason` counts as missing, like in the native layer. Executor stats are only
      // kept on a message that ends a turn.
      val finishReason = messageJsonObject.get("finish_reason")?.asStringOrNull()
      return Message(
        Role.MODEL,
        Contents.of(contents),
        toolCalls,
        channels,
        finishReason = finishReason,
        executorStats =
          if (finishReason != null) {
            messageJsonObject.objectOrNull("executor_stats")?.let(::parseExecutorStats)
          } else {
            null
          },
      )
    }
  }
}

/** A callback for receiving streaming message responses. */
interface MessageCallback {
  /**
   * Called when a new message chunk is available from the model.
   *
   * This method may be called multiple times for a single `sendMessageStream` call as the model
   * streams its response. Its last call, right before [onDone], gets a message without content
   * whose [Message.finishReason] and [Message.executorStats] say how the turn ended. A turn that
   * fails has no such message.
   *
   * @param message The message chunk.
   */
  fun onMessage(message: Message)

  /**
   * Called when all message chunks are sent for a given `sendMessageStream` call.
   *
   * If the model response includes tool calls, this method is called *after* the tool calls have
   * been executed and their responses have been sent back to the model.
   */
  fun onDone()

  /**
   * Called when an error occurs during the response streaming process.
   *
   * @param throwable The error that occurred.
   */
  fun onError(throwable: Throwable)
}
