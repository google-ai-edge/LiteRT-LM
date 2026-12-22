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

/** A wrapper for the native JNI methods. */
internal object LiteRtLmJni {

  init {
    NativeLibraryLoader.load()
  }

  /**
   * Creates a new LiteRT-LM engine.
   *
   * @param modelPath The path to the model file.
   * @param backend The backend to use for the engine. It should be the string of the corresponding
   *   value in `litert::lm::Backend`, or empty to let the engine choose its default.
   * @param visionBackend The backend to use for the vision executor. If empty, vision executor will
   *   not be initialized. It should be the string of the corresponding value in
   *   `litert::lm::Backend`.
   * @param audioBackend The backend to use for the audio executor. If empty, audio executor will
   *   not be initialized. It should be the string of the corresponding value in
   *   `litert::lm::Backend`.
   * @param maxNumTokens The maximum number of tokens to be processed by the engine. When
   *   non-positive, use the engine's default.
   * @param maxNumImages The maximum number of images the model can handle. When non-positive, use
   *   the engine's default.
   * @param cacheDir The directory for cache files.
   * @param enableBenchmark Whether to enable benchmark or not.
   * @param enableSpeculativeDecoding Deprecated: whether to enable speculative decoding. Ignored
   *   when [speculativeDecodingMode] is set.
   * @param mainNpuNativeLibraryDir The directory for the main backend NPU libraries.
   * @param visionNpuNativeLibraryDir The directory for the vision backend NPU libraries.
   * @param audioNpuNativeLibraryDir The directory for the audio backend NPU libraries.
   * @param mainBackendNumThreads The number of threads for the main backend (CPU).
   * @param audioBackendNumThreads The number of threads for the audio backend (CPU).
   * @param maxVisionTokensPerImage The maximum vision tokens per image. When non-positive, use the
   *   engine's default.
   * @param activationDataType The activation data type override for inference. When negative, use
   *   the engine's default.
   * @param enableYnnpack Whether to enable YNNPACK. When null, use the engine's default.
   * @param speculativeDecodingMode The [SpeculativeDecodingMode.value] of the engine's default
   *   speculative decoding config, or null to leave unset.
   * @param speculativeLenience The lenience of the engine's default speculative decoding config, or
   *   null to leave unset.
   * @param gpuUseIrModel Experimental. Whether the GPU backend uses the IrModel initialization
   *   pipeline. Only affects executors on the GPU backend. When null, use the engine's default.
   * @param enableNeonForNpuGreedySampling Whether to use NEON for NPU greedy sampling.
   * @param useHwMaskingForNpu Whether to use handwritten masking for NPU.
   * @param useHwCacheUpdateForNpu Whether to use handwritten KV-cache update for NPU.
   * @param useHwPleForNpu Whether to use handwritten PLE for NPU.
   * @param visionWarmup Whether to warm up the vision encoder on engine creation. When null, warm
   *   up only if the vision backend is NPU.
   * @return A pointer to the native engine instance.
   */
  external fun nativeCreateEngine(
    modelPath: String,
    backend: String,
    visionBackend: String,
    audioBackend: String,
    maxNumTokens: Int,
    maxNumImages: Int,
    cacheDir: String,
    enableBenchmark: Boolean,
    enableSpeculativeDecoding: Boolean?,
    mainNpuNativeLibraryDir: String,
    visionNpuNativeLibraryDir: String,
    audioNpuNativeLibraryDir: String,
    mainBackendNumThreads: Int,
    audioBackendNumThreads: Int,
    maxVisionTokensPerImage: Int,
    activationDataType: Int = -1,
    enableYnnpack: Boolean? = null,
    speculativeDecodingMode: Int? = null,
    speculativeLenience: Float? = null,
    gpuUseIrModel: Boolean? = null,
    enableNeonForNpuGreedySampling: Boolean? = null,
    useHwMaskingForNpu: Boolean? = null,
    useHwCacheUpdateForNpu: Boolean? = null,
    useHwPleForNpu: Boolean? = null,
    visionWarmup: Boolean? = null,
  ): Long

  /**
   * Creates a new LiteRT-LM engine for benchmarking.
   *
   * @param modelPath The path to the model file.
   * @param backend The backend to use for the engine.
   * @param visionBackend The backend to use for the vision executor. If empty, the vision executor
   *   will not be initialized.
   * @param audioBackend The backend to use for the audio executor. If empty, the audio executor
   *   will not be initialized.
   * @param prefillTokens The number of tokens to prefill.
   * @param decodeTokens The number of tokens to decode.
   * @param cacheDir The directory for cache files.
   * @param mainNpuNativeLibraryDir The directory for the main backend NPU libraries.
   * @param visionNpuNativeLibraryDir The directory for the vision backend NPU libraries.
   * @param audioNpuNativeLibraryDir The directory for the audio backend NPU libraries.
   * @param enableSpeculativeDecoding Deprecated: whether to enable speculative decoding. Ignored
   *   when [speculativeDecodingMode] is set.
   * @param enableYnnpack Whether to enable YNNPACK. When null, use the engine's default.
   * @param maxNumTokens The maximum number of tokens to be processed by the engine. When
   *   non-positive, use the engine's default.
   * @param speculativeDecodingMode The [SpeculativeDecodingMode.value] of the engine's default
   *   speculative decoding config, or null to leave unset.
   * @param speculativeLenience The lenience of the engine's default speculative decoding config, or
   *   null to leave unset.
   * @param gpuUseIrModel Experimental. Whether the GPU backend uses the IrModel initialization
   *   pipeline. Only affects executors on the GPU backend. When null, use the engine's default.
   * @param enableNeonForNpuGreedySampling Whether to use NEON for NPU greedy sampling.
   * @param useHwMaskingForNpu Whether to use handwritten masking for NPU.
   * @param useHwCacheUpdateForNpu Whether to use handwritten KV-cache update for NPU.
   * @param useHwPleForNpu Whether to use handwritten PLE for NPU.
   * @return A pointer to the native engine instance.
   */
  external fun nativeCreateBenchmark(
    modelPath: String,
    backend: String,
    visionBackend: String,
    audioBackend: String,
    prefillTokens: Int,
    decodeTokens: Int,
    cacheDir: String,
    mainNpuNativeLibraryDir: String,
    visionNpuNativeLibraryDir: String,
    audioNpuNativeLibraryDir: String,
    enableSpeculativeDecoding: Boolean?,
    enableYnnpack: Boolean? = null,
    maxNumTokens: Int = -1,
    speculativeDecodingMode: Int? = null,
    speculativeLenience: Float? = null,
    gpuUseIrModel: Boolean? = null,
    enableNeonForNpuGreedySampling: Boolean? = null,
    useHwMaskingForNpu: Boolean? = null,
    useHwCacheUpdateForNpu: Boolean? = null,
    useHwPleForNpu: Boolean? = null,
  ): Long

  /**
   * Delete the LiteRT-LM engine.
   *
   * @param enginePointer A pointer to the native engine instance.
   */
  external fun nativeDeleteEngine(enginePointer: Long)

  /**
   * Creates a new LiteRT-LM session.
   *
   * @param enginePointer A pointer to the native engine instance.
   * @param samplerConfig The sampler configuration.
   * @param loraPath Path to the LoRA weights file.
   * @param audioLoraPath Path to the Audio LoRA weights file.
   * @param enableSpeculativeDecoding Deprecated: whether to enable speculative decoding. Ignored
   *   when [speculativeDecodingMode] is set.
   * @param speculativeDecodingMode The [SpeculativeDecodingMode.value] of the session's speculative
   *   decoding config, or null to inherit the engine's.
   * @param speculativeLenience The lenience of the session's speculative decoding config, or null
   *   to inherit the engine's.
   * @param maxOutputTokens The maximum number of tokens to generate in a decode step, or null to
   *   use the runtime default.
   * @param applyPromptTemplate Whether the session applies the prompt template to the input data,
   *   or null to use the runtime default.
   * @return A pointer to the native session instance.
   */
  external fun nativeCreateSession(
    enginePointer: Long,
    samplerConfig: SamplerConfig?,
    loraPath: String?,
    audioLoraPath: String?,
    enableSpeculativeDecoding: Boolean?,
    speculativeDecodingMode: Int?,
    speculativeLenience: Float?,
    maxOutputTokens: Int?,
    applyPromptTemplate: Boolean?,
  ): Long

  /**
   * Delete the LiteRT-LM session.
   *
   * @param sessionPointer A pointer to the native session instance.
   */
  external fun nativeDeleteSession(sessionPointer: Long)

  /**
   * Clones the LiteRT-LM session.
   *
   * @param sessionPointer A pointer to the native session instance.
   * @return A pointer to the cloned native session instance.
   * @throws LiteRtLmJniException if the underlying native method fails.
   */
  external fun nativeCloneSession(sessionPointer: Long): Long

  /**
   * Runs the prefill step for the given input data.
   *
   * @param sessionPointer A pointer to the native session instance.
   * @param inputData An array of {@link InputData} to be processed by the model.
   * @throws LiteRtLmJniException if the underlying native method fails.
   */
  external fun nativeRunPrefill(sessionPointer: Long, inputData: Array<InputData>)

  /**
   * Runs the decode step.
   *
   * @param sessionPointer A pointer to the native session instance.
   * @return The generated content.
   * @throws LiteRtLmJniException if the underlying native method fails.
   */
  external fun nativeRunDecode(sessionPointer: Long): String

  /**
   * Runs the decode step in a streaming fashion.
   *
   * <p>The [callback] will only receive callback if this method returns normally.
   *
   * @param sessionPointer A pointer to the native session instance.
   * @param callback The callback to receive the streaming responses.
   * @throws LiteRtLmJniException if the stream can't be started.
   */
  external fun nativeRunDecodeAsync(sessionPointer: Long, callback: JniInferenceCallback)

  /**
   * Scores the target texts given the input data added by the prefill steps.
   *
   * @param sessionPointer A pointer to the native session instance.
   * @param targets The target texts to score.
   * @param storeTokenLengths Whether to return the number of tokens of each target text.
   * @return The scores of the target texts, in the order of [targets].
   * @throws LiteRtLmJniException if the underlying native method fails.
   */
  @Suppress("KotlinArray") // JNI receives the targets as a Java String[].
  external fun nativeRunTextScoring(
    sessionPointer: Long,
    targets: Array<String>,
    storeTokenLengths: Boolean,
  ): TextScoringResult

  /**
   * The result of [nativeRunTextScoring], with one element per target text in each array.
   *
   * <p>Keep the data types simple (arrays) to avoid constructing complex JVM objects in the native
   * layer.
   *
   * @property scores The log likelihood of each target text.
   * @property tokenLengths The number of tokens of each target text, or null if they were not
   *   requested.
   * @property tokenScores The log likelihood of each token of each target text, or null if the
   *   runtime didn't report them.
   */
  @Suppress("KotlinArray") // Built by JNI from native arrays; Session converts them to lists.
  class TextScoringResult(
    val scores: FloatArray,
    val tokenLengths: IntArray?,
    val tokenScores: Array<FloatArray>?,
  )

  /**
   * Gets the benchmark info for the session.
   *
   * @param sessionPointer A pointer to the native session instance.
   * @return The benchmark info.
   * @throws LiteRtLmJniException if the underlying native method fails, e.g. if the benchmark is
   *   not enabled.
   */
  external fun nativeSessionGetBenchmarkInfo(sessionPointer: Long): BenchmarkInfo

  /**
   * Generates content from the given input data.
   *
   * @param sessionPointer A pointer to the native session instance.
   * @param inputData An array of {@link InputData} to be processed by the model.
   * @return The generated content.
   */
  external fun nativeGenerateContent(sessionPointer: Long, inputData: Array<InputData>): String

  /**
   * Generates content from the given input data in a streaming fashion.
   *
   * <p>The [callback] will only receive callback if this method returns normally.
   *
   * @param sessionPointer A pointer to the native session instance.
   * @param inputData An array of {@link InputData} to be processed by the model.
   * @param callback The callback to receive the streaming responses.
   */
  external fun nativeGenerateContentStream(
    sessionPointer: Long,
    inputData: Array<InputData>,
    callback: JniInferenceCallback,
  )

  /**
   * Callback for the nativeGenerateContentStream and nativeRunDecodeAsync.
   *
   * <p>Keep the data type simple (string) to avoid constructing complex JVM object in native layer.
   */
  interface JniInferenceCallback {
    /**
     * Called when a new response is generated.
     *
     * @param response The response string.
     */
    fun onNext(response: String)

    /** Called when the inference is done and finished successfully. */
    fun onDone()

    /**
     * Called when an error occurs.
     *
     * @param statusCode The int value of the underlying Status::code returned.
     * @param message The message.
     */
    fun onError(statusCode: Int, message: String)
  }

  /**
   * Cancels the ongoing inference process.
   *
   * @param sessionPointer A pointer to the native session instance.
   */
  external fun nativeCancelProcess(sessionPointer: Long)

  /**
   * Creates a new LiteRT-LM conversation.
   *
   * @param enginePointer A pointer to the native engine instance.
   * @param samplerConfig The sampler configuration.
   * @param systemMessageJsonString The system instruction to be used in the conversation.
   * @param toolsDescriptionJsonString A json string of a list of tool definitions (Open API json).
   *   could be used.
   * @param channelsJsonString A json string of a list of channel definitions. If null, use the
   *   default from the model or engine. If empty, channels will be disabled.
   * @param enableConversationConstrainedDecoding Whether to enable conversation constrained
   *   decoding.
   * @param filterChannelContentFromKvCache Whether to filter channel content from the KV cache.
   * @param prefillPrefaceOnInit Whether to prefill the preface when initializing the conversation.
   * @param repetitionPenaltyConfig Configuration for repetition penalty.
   * @param maxOutputToken The maximum number of output tokens. For thinking models, both thinking
   *   (reasoning) tokens and the final response tokens count towards this limit. When non-positive,
   *   use the default.
   * @param thinkingConfig Configuration for thinking/reasoning generation.
   * @param enableSpeculativeDecoding Deprecated: whether to enable speculative decoding. Ignored
   *   when [speculativeDecodingMode] is set.
   * @param speculativeDecodingMode The [SpeculativeDecodingMode.value] of the conversation's
   *   speculative decoding config, or null to inherit the engine's.
   * @param speculativeLenience The lenience of the conversation's speculative decoding config, or
   *   null to inherit the engine's.
   * @return A pointer to the native conversation instance.
   */
  external fun nativeCreateConversation(
    enginePointer: Long,
    samplerConfig: SamplerConfig?,
    messageJsonString: String,
    toolsDescriptionJsonString: String,
    channelsJsonString: String?,
    extraContextJsonString: String,
    enableConversationConstrainedDecoding: Boolean,
    filterChannelContentFromKvCache: Boolean?,
    overwritePromptTemplate: String?,
    loraPath: String?,
    audioLoraPath: String?,
    prefillPrefaceOnInit: Boolean,
    maxOutputToken: Int,
    thinkingConfig: ThinkingConfig?,
    enableResponseFormat: Boolean,
    enableSpeculativeDecoding: Boolean?,
    speculativeDecodingMode: Int?,
    speculativeLenience: Float?,
  ): Long

  /**
   * Deletes the LiteRT-LM conversation.
   *
   * @param conversationPointer A pointer to the native conversation instance.
   */
  external fun nativeDeleteConversation(conversationPointer: Long)

  /**
   * Clones the LiteRT-LM conversation.
   *
   * @param conversationPointer A pointer to the native conversation instance.
   * @return A pointer to the cloned native conversation instance.
   * @throws LiteRtLmJniException if the underlying native method fails.
   */
  external fun nativeCloneConversation(conversationPointer: Long): Long

  /**
   * Send message from the given input data asynchronously.
   *
   * <p>The [callback] will only receive callback if this method returns normally.
   *
   * @param conversationPointer A pointer to the native conversation instance.
   * @param messageJsonString The message to be processed by the native conversation instance.
   * @param extraContextJsonString The extra context to be used in the template in JSON string
   *   format.
   * @param callback The callback to receive the streaming responses.
   * @param visualTokenBudget The visual token budget. Only supported by Gemma4 currently. Null for
   *   default.
   * @param repetitionPenaltyConfig Configuration for repetition penalty.
   * @param noRepeatNgramConfig Configuration for no repeat ngram.
   * @param suppressTokens An array of token IDs to suppress.
   * @param maxOutputToken The maximum number of output tokens. For thinking models, both thinking
   *   (reasoning) tokens and the final response tokens count towards this limit. When non-positive,
   *   use the default.
   * @param thinkingConfig Configuration for thinking/reasoning generation.
   * @param toolChoiceType The tool choice type from [toNativeType], or 0 for no tool choice.
   *   [ToolChoice.AllowedTools] is 6 if [ToolChoice.AllowedTools.required] is true, else 5.
   * @param toolChoiceNames The function names of the tool choice from [toNativeNames].
   */
  external fun nativeSendMessageAsync(
    conversationPointer: Long,
    messageJsonString: String,
    extraContextJsonString: String,
    callback: JniMessageCallback,
    visualTokenBudget: Int?,
    repetitionPenaltyConfig: RepetitionPenaltyConfig?,
    noRepeatNgramConfig: NoRepeatNgramConfig?,
    suppressTokens: IntArray?,
    maxOutputToken: Int,
    thinkingConfig: ThinkingConfig?,
    constraintType: Int,
    constraintString: String?,
    toolChoiceType: Int,
    toolChoiceNames: Array<String>?,
  )

  /**
   * Send message from the given input data synchronously.
   *
   * @param conversationPointer A pointer to the native conversation instance.
   * @param messageJsonString The message to be processed by the native conversation instance.
   * @param extraContextJsonString The extra context to be used in the template in JSON string
   *   format.
   * @param visualTokenBudget The visual token budget. Only supported by Gemma4 currently. Null for
   *   default.
   * @param repetitionPenaltyConfig Configuration for repetition penalty.
   * @param noRepeatNgramConfig Configuration for no repeat ngram.
   * @param suppressTokens An array of token IDs to suppress.
   * @param maxOutputToken The maximum number of output tokens. For thinking models, both thinking
   *   (reasoning) tokens and the final response tokens count towards this limit. When non-positive,
   *   use the default.
   * @param thinkingConfig Configuration for thinking/reasoning generation.
   * @param toolChoiceType The tool choice type from [toNativeType], or 0 for no tool choice.
   *   [ToolChoice.AllowedTools] is 6 if [ToolChoice.AllowedTools.required] is true, else 5.
   * @param toolChoiceNames The function names of the tool choice from [toNativeNames].
   * @return The response message in JSON string format.
   */
  external fun nativeSendMessage(
    conversationPointer: Long,
    messageJsonString: String,
    extraContextJsonString: String,
    visualTokenBudget: Int?,
    repetitionPenaltyConfig: RepetitionPenaltyConfig?,
    noRepeatNgramConfig: NoRepeatNgramConfig?,
    suppressTokens: IntArray?,
    maxOutputToken: Int,
    thinkingConfig: ThinkingConfig?,
    constraintType: Int,
    constraintString: String?,
    toolChoiceType: Int,
    toolChoiceNames: Array<String>?,
  ): String

  /**
   * Cancels the ongoing conversation process.
   *
   * @param conversationPointer A pointer to the native conversation instance.
   */
  external fun nativeConversationCancelProcess(conversationPointer: Long)

  /**
   * Gets the benchmark info for the conversation.
   *
   * @param conversationPointer A pointer to the native conversation instance.
   * @return The benchmark info.
   * @throws LiteRtLmJniException if the underlying native method fails.
   */
  external fun nativeConversationGetBenchmarkInfo(conversationPointer: Long): BenchmarkInfo

  /**
   * Gets the number of tokens in the conversation KV Cache.
   *
   * @param conversationPointer A pointer to the native conversation instance.
   * @return The number of tokens.
   * @throws LiteRtLmJniException if the underlying native method fails.
   */
  external fun nativeConversationGetTokenCount(conversationPointer: Long): Int

  /**
   * Renders the message into a string for testing purposes.
   *
   * @param conversationPointer A pointer to the native conversation instance.
   * @param messageJsonString The message in JSON string format.
   * @param extraContextJsonString The extra context in JSON string format.
   * @return The rendered message string.
   */
  external fun nativeConversationRenderMessageIntoString(
    conversationPointer: Long,
    messageJsonString: String,
    extraContextJsonString: String,
  ): String

  /**
   * Renders the preface into a string for testing purposes.
   *
   * @param conversationPointer A pointer to the native conversation instance.
   * @return The rendered preface string.
   */
  external fun nativeConversationRenderPrefaceIntoString(conversationPointer: Long): String

  /**
   * Callback for the nativeSendMessageAsync.
   *
   * <p>Keep the data type simple (string) to avoid constructing complex JVM object in native layer.
   */
  interface JniMessageCallback {
    /**
     * Called when a message is received.
     *
     * @param messageJsonString The message in JSON string format.
     */
    fun onMessage(messageJsonString: String)

    /**
     * Called when the message stream is done.
     *
     * @param endOfTurnJson The end-of-turn message in JSON string format, e.g. `{"role":
     *   "assistant", "finish_reason": "stop", "executor_stats": {...}}`, or null if the turn ended
     *   without one.
     */
    fun onDone(endOfTurnJson: String?)

    /**
     * Called when an error occurs.
     *
     * @param statusCode The int value of the underlying Status::code returned.
     * @param message The message.
     */
    fun onError(statusCode: Int, message: String)
  }

  /**
   * Sets the minimum log severity for the native LiteRT-LM library.
   *
   * @param logSeverity The minimum log level to set. See [LogSeverity].
   */
  external fun nativeSetMinLogSeverity(logSeverity: Int)

  /**
   * Loads a LiteRT-LM file from the given path for model info queries.
   *
   * @param modelPath The path to the model file.
   * @return A pointer to the native model info wrapper instance.
   */
  external fun nativeCreateModelInfo(modelPath: String): Long

  /**
   * Deletes a loaded LiteRT-LM model info instance and frees resources.
   *
   * @param modelInfoPointer A pointer to the native model info instance.
   */
  external fun nativeDeleteModelInfo(modelInfoPointer: Long)

  /**
   * Returns true if the loaded LiteRT-LM file supports speculative decoding.
   *
   * @param modelInfoPointer A pointer to the native model info instance.
   * @return True if speculative decoding is supported, false otherwise.
   */
  external fun nativeHasSpeculativeDecodingSupport(modelInfoPointer: Long): Boolean

  /**
   * Returns true if the model supports thinking / reasoning.
   *
   * @param modelInfoPointer A pointer to the native model info instance.
   * @return True if thinking is supported, false otherwise.
   */
  external fun nativeSupportsThinking(modelInfoPointer: Long): Boolean

  /**
   * Returns true if the model supports function calling / tool use.
   *
   * @param modelInfoPointer A pointer to the native model info instance.
   * @return True if function calling is supported, false otherwise.
   */
  external fun nativeSupportsFunctionCalling(modelInfoPointer: Long): Boolean

  /**
   * Returns the default sampler type.
   *
   * @param modelInfoPointer A pointer to the native model info instance.
   * @return The sampler type integer value.
   */
  external fun nativeSamplerType(modelInfoPointer: Long): Int

  /**
   * Returns the default sampler temperature.
   *
   * @param modelInfoPointer A pointer to the native model info instance.
   * @return The sampler temperature.
   */
  external fun nativeSamplerTemp(modelInfoPointer: Long): Float

  /**
   * Returns the default sampler top_k.
   *
   * @param modelInfoPointer A pointer to the native model info instance.
   * @return The sampler top_k.
   */
  external fun nativeSamplerTopK(modelInfoPointer: Long): Int

  /**
   * Returns the default sampler top_p.
   *
   * @param modelInfoPointer A pointer to the native model info instance.
   * @return The sampler top_p.
   */
  external fun nativeSamplerTopP(modelInfoPointer: Long): Float

  /**
   * Returns true if the model supports the given input modality.
   *
   * @param modelInfoPointer A pointer to the native model info instance.
   * @param modality The modality integer value (0 = Text, 1 = Vision, 2 = Audio, 3 = Video).
   * @return True if the modality is supported, false otherwise.
   */
  external fun nativeSupportsInputModality(modelInfoPointer: Long, modality: Int): Boolean

  /**
   * Returns the maximum vision token budget for the model.
   *
   * @param modelInfoPointer A pointer to the native model info instance.
   * @return The maximum vision token budget, or -1 if not defined.
   */
  external fun nativeMaxVisionTokenBudget(modelInfoPointer: Long): Int

  /** Returns the maximum supported context tokens for the loaded LiteRT-LM file. */
  external fun nativeMaxContextTokens(modelInfoPointer: Long): Int

  /** Returns true if the model has dynamic context. */
  external fun nativeIsDynamicContext(modelInfoPointer: Long): Boolean

  /**
   * Returns the list of vision signature selection choices, or null if vision is not supported.
   *
   * @param modelInfoPointer A pointer to the native model info instance.
   * @return An IntArray of supported lengths, or null.
   */
  external fun nativeVisionSignatureSelection(modelInfoPointer: Long): IntArray?

  /**
   * Returns the minimum LiteRT-LM runtime version required to run this model.
   *
   * @param modelInfoPointer A pointer to the native model info instance.
   * @return The minimum runtime version string, or null if not defined.
   */
  external fun nativeMinRuntimeVersion(modelInfoPointer: Long): String?

  /**
   * Returns the list of supported backends for a given modality ordered by priority.
   *
   * @param modelInfoPointer A pointer to the native model info instance.
   * @param modality The modality integer value (0 = Text, 1 = Vision, 2 = Audio, 3 = Video).
   * @return An IntArray of supported backends ordered by priority, or null.
   */
  external fun nativeModalitySupportedBackends(modelInfoPointer: Long, modality: Int): IntArray?

  /**
   * Returns the NPU brand of the model for a given modality.
   *
   * @param modelInfoPointer A pointer to the native model info instance.
   * @param modality The modality integer value (0 = Text, 1 = Vision, 2 = Audio, 3 = Video).
   * @return The NPU brand int value (0 = Unknown, 1 = Qualcomm, 2 = Google Tensor, 3 = MediaTek, 4
   *   = Intel, 5 = Samsung).
   */
  external fun nativeModalityNpuBrand(modelInfoPointer: Long, modality: Int): Int

  /**
   * Returns the NPU SoC name string for a given modality, or null if not set.
   *
   * @param modelInfoPointer A pointer to the native model info instance.
   * @param modality The modality integer value (0 = Text, 1 = Vision, 2 = Audio, 3 = Video).
   * @return The SoC name string (e.g. 'SM8750'), or null.
   */
  external fun nativeModalitySocName(modelInfoPointer: Long, modality: Int): String?

  /**
   * Returns the model type integer value (0 = Unknown, 1 = LLM, 2 = Embedding).
   *
   * @param modelInfoPointer A pointer to the native model info instance.
   * @return The model type integer value.
   */
  external fun nativeModelType(modelInfoPointer: Long): Int

  /** Returns the output embedding dimension, or -1 if not defined. */
  external fun nativeEmbeddingDimension(modelInfoPointer: Long): Int

  /**
   * Returns the list of embedding signature selection choices, or null if not defined.
   *
   * @param modelInfoPointer A pointer to the native model info instance.
   * @return An IntArray of supported lengths, or null.
   */
  external fun nativeEmbeddingSignatureSelection(modelInfoPointer: Long): IntArray?

  /** Creates a new LiteRT-LM embedding engine. */
  external fun nativeCreateEmbeddingEngine(
    modelFd: Int,
    modelPath: String,
    backend: String,
    visionBackend: String,
    audioBackend: String,
    cacheDir: String,
    mainNpuNativeLibraryDir: String,
    visionNpuNativeLibraryDir: String,
    audioNpuNativeLibraryDir: String,
    mainBackendNumThreads: Int,
    audioBackendNumThreads: Int,
    maxInputLength: Int,
    visionTokensPerImage: Int,
    activationDataType: Int = -1,
    minVisionTokensPerImage: Int? = null,
  ): Long

  /** Deletes the LiteRT-LM embedding engine. */
  external fun nativeDeleteEmbeddingEngine(embeddingEnginePointer: Long)

  /** Computes embedding for the input data. */
  external fun nativeComputeEmbedding(
    embeddingEnginePointer: Long,
    inputData: Array<InputData>,
    normalize: Boolean?,
    insertSpecialTokens: Boolean?,
    outputSize: Int?,
    visionTokensPerImage: Int?,
  ): EmbeddingResponse

  /** Computes embeddings for a batch of input data requests. */
  external fun nativeComputeEmbeddingBatch(
    embeddingEnginePointer: Long,
    inputDataBatch: Array<Array<InputData>>,
    normalize: Boolean?,
    insertSpecialTokens: Boolean?,
    outputSize: Int?,
    visionTokensPerImage: Int?,
  ): Array<EmbeddingResponse>

  /** Callback invoked from native ModelSync to fetch a byte range `[offset, offset + length)`. */
  interface JniRangeFetcher {
    /**
     * Fetches `[offset, offset + length)` and writes chunks using [nativeModelSyncRangeWriterWrite]
     * on [writerPointer].
     *
     * @return `LiteRtLmStatusCode` integer (`0` for `OK`).
     */
    fun fetch(offset: Long, length: Long, writerPointer: Long): Int
  }

  /** Streams a byte slice into the native `LiteRtLmModelSyncRangeWriter`. */
  @Suppress("KotlinArray") // JNI boundary takes jbyteArray to avoid per-byte boxing.
  external fun nativeModelSyncRangeWriterWrite(
    writerPointer: Long,
    data: ByteArray,
    offset: Int,
    length: Int,
  ): Boolean

  /** Records an optional diagnostic error message on the native `LiteRtLmModelSyncRangeWriter`. */
  external fun nativeModelSyncRangeWriterSetError(writerPointer: Long, message: String?)

  /** Computes and returns an immutable [SyncPlan] for `localModelPath` vs `fetcher`. */
  external fun nativeCreateModelSyncPlan(
    localModelPath: String,
    fetcher: JniRangeFetcher,
    fullDownloadThreshold: Double?,
  ): SyncPlan

  /** Synchronizes `localModelPath` with `fetcher`, writing the result to `outputModelPath`. */
  external fun nativeModelSyncUpdate(
    localModelPath: String,
    outputModelPath: String,
    fetcher: JniRangeFetcher,
    fullDownloadThreshold: Double?,
  )

  /** Synchronizes `modelId` inside `cacheDir` and returns the cached model path. */
  external fun nativeModelSyncCacheSync(
    cacheDir: String,
    modelId: String,
    fetcher: JniRangeFetcher,
    fullDownloadThreshold: Double?,
  ): String
}
