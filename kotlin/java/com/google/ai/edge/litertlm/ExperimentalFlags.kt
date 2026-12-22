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

/**
 * Experimental flags for the LiteRT-LM.
 *
 * This class is experimental, may change or be removed without notice.
 *
 * To access this APi, the caller need annotation `@OptIn(ExperimentalApi::class)`.
 */
@ExperimentalApi
object ExperimentalFlags {

  /**
   * Whether to enable benchmark.
   *
   * Note: This flag is read only when a new [Engine] is created. Changing this value will not
   * affect any existing [Engine] or [Conversation] instances.
   */
  var enableBenchmark: Boolean = false

  /**
   * Whether to enable speculative decoding.
   *
   * Deprecated: use [EngineConfig.speculativeDecodingConfig] instead. Read only when that config
   * sets no mode: `true` is mode [SpeculativeDecodingMode.ON] and `false` is mode
   * [SpeculativeDecodingMode.OFF]; `null` leaves the runtime default (off).
   *
   * Note: This flag is read only when a new [Engine] is created. Changing this value will not
   * affect any existing [Engine] or [Conversation] instances.
   */
  @Deprecated("Use EngineConfig.speculativeDecodingConfig instead.")
  var enableSpeculativeDecoding: Boolean? = null

  /**
   * Whether to enable conversation constrained decoding. This is primarily used for function
   * calling.
   *
   * Note: This flag is read only when a new [Conversation] is created. Changing this value will not
   * affect any existing [Conversation] instances.
   */
  var enableConversationConstrainedDecoding: Boolean = false

  /**
   * Whether to convert the function and parameter names in to snake case for tool calling.
   *
   * Kotlin idiomatic style uses camelCase for names. However, many large language models are
   * predominantly trained on datasets where snake_case is common.
   *
   * By default, this API converts Kotlin camelCase names to snake_case to potentially improve tool
   * calling performance with models more familiar with snake_case.
   *
   * While the choice between snake_case and camelCase often has minimal impact, it can be
   * significant for smaller, fine-tuned models that were trained exclusively with one convention.
   *
   * Set this flag to `false` if your model is specifically trained with camelCase tool descriptions
   * to skip the conversion. Otherwise, the default of `true` (using snake_case) is recommended.
   *
   * Note: This flag is read only when a new [Conversation] is created. Changing this value will not
   * affect any existing [Conversation] instances.
   */
  var convertCamelToSnakeCaseInToolDescription: Boolean = true

  /**
   * Whether to filter channel content from the KV cache.
   *
   * If true, channel content (e.g. reasoning) will be filtered from the KV cache.
   *
   * Note: This flag is read only when a new [Conversation] is created. Changing this value will not
   * affect any existing [Conversation] instances.
   */
  var filterChannelContentFromKvCache: Boolean? = null

  /**
   * A prompt template to overwrite the default one.
   *
   * Note: This flag is read only when a new [Conversation] is created. Changing this value will not
   * affect any existing [Conversation] instances.
   */
  @Deprecated("Use ConversationConfig.chatTemplate instead.")
  var overwritePromptTemplate: String? = null

  /**
   * The visual token budget.
   *
   * The number of visual tokens that the model can generate for a single image. If null, there is
   * no budget limit and the engine uses as much as needed.
   *
   * Currently, this is only supported by Gemma4. If this flag is set for a non-Gemma4 model, it
   * will result in a no-op. The Gemma4 budget options are 70, 140, 280, 560, or 1120 tokens. See
   * https://ai.google.dev/gemma/docs/capabilities/vision#variable-resolution for more details.
   *
   * Note:
   * 1. This flag takes effect immediately and change alter the behavior of created [Conversation].
   * 2. If the flag is set before the [Engine] is created, it determines the max visual tokens per
   *    image for the [Engine]. For [Conversation] using the same [Engine], if the value is updated
   *    after the [Conversation] is created, the value should not be set to a value that exceeds the
   *    engine's max visual tokens per image.
   */
  var visualTokenBudget: Int? = null

  /**
   * Whether YNNPACK should delegate supported CPU operations before XNNPACK.
   *
   * If null, use the engine's default. If true, force enable YNNPACK. If false, force disable
   * YNNPACK.
   *
   * Note: This flag is read only when a new [Engine] is created or [benchmark] is called. Changing
   * this value will not affect any existing [Engine], [Conversation], or [Session] instances.
   *
   * The Android and JVM Maven releases include YNNPACK (Android via
   * `com.google.ai.edge.litert:litert-ynnpack`) and enable it automatically for supported models
   * when this flag is null. If a custom build does not include YNNPACK, setting this flag to true
   * makes the engine fail to initialize.
   */
  var enableYnnpack: Boolean? = null

  /**
   * Experimental: whether the GPU backend initializes models with the IrModel pipeline instead of
   * the legacy GraphFloat32 pipeline.
   *
   * This flag is experimental and may change or be removed without notice. It only affects
   * executors (main, vision and audio) that run on [Backend.GPU]; it is ignored by other backends.
   *
   * If null, use the engine's default (currently disabled). If true, force enable the IrModel
   * pipeline. If false, force disable it.
   *
   * Note: This flag is read only when a new [Engine] is created or [benchmark] is called. Changing
   * this value will not affect any existing [Engine], [Conversation], or [Session] instances.
   */
  var gpuUseIrModel: Boolean? = null

  /**
   * Whether to use NEON optimizations for greedy sampling on NPU.
   *
   * If null, defer to the model's `LlmNpuExecutorMetadata` (or false if absent). If true or false,
   * override the model's setting.
   *
   * Note: This flag is read only when a new [Engine] is created or [benchmark] is called. Changing
   * this value will not affect any existing [Engine], [Conversation], or [Session] instances.
   */
  var enableNeonForNpuGreedySampling: Boolean? = null

  /**
   * Whether to use handwritten mask update logic on NPU.
   *
   * If null, defer to the model's `LlmNpuExecutorMetadata` (or false if absent). If true or false,
   * override the model's setting.
   *
   * Note: This flag is read only when a new [Engine] is created or [benchmark] is called. Changing
   * this value will not affect any existing [Engine], [Conversation], or [Session] instances.
   */
  var useHwMaskingForNpu: Boolean? = null

  /**
   * Whether to use handwritten KV-cache update logic on NPU.
   *
   * If null, defer to the model's `LlmNpuExecutorMetadata` (or false if absent; ring-buffer models
   * always use the handwritten path). If true or false, override the model's setting.
   *
   * Note: This flag is read only when a new [Engine] is created or [benchmark] is called. Changing
   * this value will not affect any existing [Engine], [Conversation], or [Session] instances.
   */
  var useHwCacheUpdateForNpu: Boolean? = null

  /**
   * Whether to use handwritten per-layer embedding lookup on NPU.
   *
   * If null, defer to the model's `LlmNpuExecutorMetadata` (or false if absent). If true or false,
   * override the model's setting.
   *
   * Note: This flag is read only when a new [Engine] is created or [benchmark] is called. Changing
   * this value will not affect any existing [Engine], [Conversation], or [Session] instances.
   */
  var useHwPleForNpu: Boolean? = null

  /**
   * Whether to warm up the vision encoder when the [Engine] is created.
   *
   * If null, warm up only when the vision backend is [Backend.NPU]. If true or false, force the
   * warmup on or off. Warmup adds to the [Engine.initialize] time but shortens the first image
   * request.
   *
   * Note: This flag is read only when a new [Engine] is created. Changing this value will not
   * affect any existing [Engine], [Conversation], or [Session] instances.
   */
  var visionWarmup: Boolean? = null
}

// Mark this annotation itself as requiring opt-in
@RequiresOptIn(
  message = "This API is experimental and temporary. It may change or be removed without notice.",
  level = RequiresOptIn.Level.ERROR,
)
@Retention(AnnotationRetention.BINARY)
@Target(AnnotationTarget.CLASS, AnnotationTarget.FUNCTION)
annotation class ExperimentalApi
