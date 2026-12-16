// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import Foundation
import OSLog
import CLiteRTLM

/// Manages the lifecycle of a LiteRT-LM engine, providing an interface for interacting with the
/// underlying native library.
///
/// Example usage:
/// ```
/// let config = try EngineConfig(modelPath: "...")
/// let engine = Engine(engineConfig: config)
/// try await engine.initialize()
/// ```
public actor Engine {
  private let logger = Logger(
    subsystem: "com.google.odml.litertlm.swift",
    category: "Engine"
  )

  /// The configuration for the engine.
  public let engineConfig: EngineConfig

  /// The native handle to the LiteRT-LM engine. A non-nil value indicates an initialized engine.
  private var handle: OpaquePointer? = nil

  /// - Parameter engineConfig: The configuration for the engine.
  public init(engineConfig: EngineConfig) {
    self.engineConfig = engineConfig
  }

  /// Returns `true` if the engine is initialized and ready for use; `false` otherwise.
  public func isInitialized() -> Bool {
    return handle != nil
  }

  /// Initializes the native LiteRT-LM engine.
  ///
  /// **Note:** This operation can take a significant amount of time (e.g., 10 seconds) depending on
  /// the model size and device hardware. It is strongly recommended to call this method on a
  /// background thread to avoid blocking the main thread.
  ///
  /// - Throws: A `LiteRTLMError` if the engine fails to initialize.
  public func initialize() throws {
    try initializeInternal(benchmarkPrefillTokens: nil, benchmarkDecodeTokens: nil)
  }

  /// Initializes the native LiteRT-LM engine specifically for benchmarking, avoiding global state params.
  func initializeForBenchmark(prefillTokens: Int, decodeTokens: Int) throws {
    try initializeInternal(
      benchmarkPrefillTokens: prefillTokens, benchmarkDecodeTokens: decodeTokens)
  }

  private func initializeInternal(benchmarkPrefillTokens: Int?, benchmarkDecodeTokens: Int?) throws
  {
    if isInitialized() {
      throw LiteRTLMError.engine(.alreadyInitialized)
    }

    // Convert the enums to strings for passing to the native library. A `nil` backend is passed as
    // NULL, which lets the engine choose its default backend.
    let backendStr = engineConfig.backend?.rawValue
    let visionBackendStr = engineConfig.visionBackend?.rawValue
    let audioBackendStr = engineConfig.audioBackend?.rawValue

    let settings = try LiteRTLMError.create(
      "litert_lm_engine_settings_create", { .engine(.failedToCreateSettings($0)) }
    ) { out in
      litert_lm_engine_settings_create(
        engineConfig.modelPath, backendStr, visionBackendStr, audioBackendStr, out)
    }

    defer { litert_lm_engine_settings_delete(settings) }

    let settingsError: (String) -> LiteRTLMError = { .engine(.failedToCreateSettings($0)) }

    if let maxNumTokens = engineConfig.maxNumTokens {
      try LiteRTLMError.check(
        litert_lm_engine_settings_set_max_num_tokens(settings, Int32(maxNumTokens)),
        "litert_lm_engine_settings_set_max_num_tokens", settingsError)
    }
    if let cacheDir = engineConfig.cacheDir {
      try LiteRTLMError.check(
        litert_lm_engine_settings_set_cache_dir(settings, cacheDir),
        "litert_lm_engine_settings_set_cache_dir", settingsError)
    }
    if let activationDataType = engineConfig.activationDataType {
      let cActivationDataType: LiteRtLmActivationDataType
      switch activationDataType {
      case .float32:
        cActivationDataType = kLiteRtLmActivationDataTypeFloat32
      case .float16:
        cActivationDataType = kLiteRtLmActivationDataTypeFloat16
      case .int16:
        cActivationDataType = kLiteRtLmActivationDataTypeInt16
      case .int8:
        cActivationDataType = kLiteRtLmActivationDataTypeInt8
      }
      try LiteRTLMError.check(
        litert_lm_engine_settings_set_activation_data_type(settings, cActivationDataType),
        "litert_lm_engine_settings_set_activation_data_type", settingsError)
    }
    if let loraRank = engineConfig.loraRank {
      try LiteRTLMError.check(
        litert_lm_engine_settings_set_lora_rank(settings, Int32(loraRank)),
        "litert_lm_engine_settings_set_lora_rank", settingsError)
      if loraRank > 0 {
        var ranks = [Int32(loraRank)]
        let status = litert_lm_engine_settings_set_supported_lora_ranks(settings, &ranks, 1)
        guard status == kLiteRtLmStatusOk else {
          let errorMsg = LiteRTLMError.consumeLastError() ?? ""
          throw LiteRTLMError.engine(.failedToSetSupportedLoraRanks(errorMsg))
        }
      }
    }
    if let audioLoraRank = engineConfig.audioLoraRank {
      try LiteRTLMError.check(
        litert_lm_engine_settings_set_audio_lora_rank(settings, Int32(audioLoraRank)),
        "litert_lm_engine_settings_set_audio_lora_rank", settingsError)
      if audioLoraRank > 0 {
        var ranks = [Int32(audioLoraRank)]
        let status = litert_lm_engine_settings_set_supported_audio_lora_ranks(settings, &ranks, 1)
        guard status == kLiteRtLmStatusOk else {
          let errorMsg = LiteRTLMError.consumeLastError() ?? ""
          throw LiteRTLMError.engine(.failedToSetSupportedAudioLoraRanks(errorMsg))
        }
      }
    }
    if let prefill = benchmarkPrefillTokens, let decode = benchmarkDecodeTokens {
      try LiteRTLMError.check(
        litert_lm_engine_settings_enable_benchmark(settings),
        "litert_lm_engine_settings_enable_benchmark", settingsError)
      try LiteRTLMError.check(
        litert_lm_engine_settings_set_num_prefill_tokens(settings, Int32(prefill)),
        "litert_lm_engine_settings_set_num_prefill_tokens", settingsError)
      try LiteRTLMError.check(
        litert_lm_engine_settings_set_num_decode_tokens(settings, Int32(decode)),
        "litert_lm_engine_settings_set_num_decode_tokens", settingsError)
    } else if ExperimentalFlags.enableBenchmark {
      try LiteRTLMError.check(
        litert_lm_engine_settings_enable_benchmark(settings),
        "litert_lm_engine_settings_enable_benchmark", settingsError)
    }
    // The engine's default speculative decoding config. The deprecated
    // `ExperimentalFlags.enableSpeculativeDecoding` is used only when the config sets no mode.
    var speculativeDecodingConfig = engineConfig.speculativeDecodingConfig
    if speculativeDecodingConfig?.mode == nil,
      let enableSpeculativeDecoding = ExperimentalFlags.legacyEnableSpeculativeDecoding
    {
      var config = speculativeDecodingConfig ?? SpeculativeDecodingConfig()
      config.mode = enableSpeculativeDecoding ? .on : .off
      speculativeDecodingConfig = config
    }
    if let speculativeDecodingConfig = speculativeDecodingConfig {
      let cSpeculativeDecodingConfig = try makeCSpeculativeDecodingConfig(
        speculativeDecodingConfig, settingsError)
      defer { litert_lm_speculative_decoding_config_delete(cSpeculativeDecodingConfig) }
      try LiteRTLMError.check(
        litert_lm_engine_settings_set_speculative_decoding_config(
          settings, cSpeculativeDecodingConfig),
        "litert_lm_engine_settings_set_speculative_decoding_config", settingsError)
    }
    if let visualTokenBudget = ExperimentalFlags.visualTokenBudget {
      try LiteRTLMError.check(
        litert_lm_engine_settings_set_max_vision_tokens_per_image(settings, visualTokenBudget),
        "litert_lm_engine_settings_set_max_vision_tokens_per_image", settingsError)
    }
    if let gpuEnableMetalResidencySet = ExperimentalFlags.gpuEnableMetalResidencySet {
      try LiteRTLMError.check(
        litert_lm_engine_settings_set_gpu_enable_metal_residency_set(
          settings, gpuEnableMetalResidencySet),
        "litert_lm_engine_settings_set_gpu_enable_metal_residency_set", settingsError)
    }
    if let gpuUseIrModel = ExperimentalFlags.gpuUseIrModel {
      try LiteRTLMError.check(
        litert_lm_experimental_engine_settings_set_gpu_use_ir_model(settings, gpuUseIrModel),
        "litert_lm_experimental_engine_settings_set_gpu_use_ir_model", settingsError)
    }
    if let enableYnnpack = ExperimentalFlags.enableYnnpack {
      try LiteRTLMError.check(
        litert_lm_engine_settings_set_enable_ynnpack(settings, enableYnnpack),
        "litert_lm_engine_settings_set_enable_ynnpack", settingsError)
    }

    let engine = try LiteRTLMError.create(
      "litert_lm_engine_create", { .engine(.failedToCreateEngine($0)) }
    ) { out in
      litert_lm_engine_create(settings, out)
    }

    self.handle = engine
  }

  /// Creates a new `Conversation` from the initialized engine.
  ///
  /// - Parameter ConversationConfig: The configuration for the conversation.
  /// - Returns: `Conversation` The created conversation.
  /// - Throws: A `LiteRTLMError` if the conversation creation fails.
  ///
  public func createConversation(with config: ConversationConfig? = nil) throws -> Conversation {
    guard isInitialized() else {
      throw LiteRTLMError.engine(.notInitialized)
    }

    // We can force unwrap handle here because the engine is guaranteed to be initialized, and
    // initialization will set the handle.
    let engineHandle = self.handle!

    let conversationConfig = config ?? ConversationConfig()

    let systemMessage = conversationConfig.systemMessage
    let initialSystemMessageCount = conversationConfig.initialMessages.filter { $0.role == .system }
      .count

    if systemMessage != nil && initialSystemMessageCount > 0 {
      throw LiteRTLMError.config(.multipleSystemMessages)
    }
    if initialSystemMessageCount > 1 {
      throw LiteRTLMError.config(.multipleSystemMessages)
    }

    let toolManager = try ToolManager(tools: conversationConfig.tools)

    let systemMessageJsonStr = (try? conversationConfig.systemMessage?.contents.jsonString) ?? ""
    let toolDescriptionJsonStr = toolManager.toolsJsonDescription

    let initialMessagesJson = conversationConfig.initialMessages.map { $0.toJson }
    let messagesJsonStr: String
    if !initialMessagesJson.isEmpty,
      let messagesData = try? JSONSerialization.data(
        withJSONObject: initialMessagesJson, options: []),
      let serializedStr = String(data: messagesData, encoding: .utf8)
    {
      messagesJsonStr = serializedStr
    } else {
      messagesJsonStr = ""
    }

    let cSessionConfig = try makeCSessionConfig(
      samplerConfig: conversationConfig.samplerConfig,
      loraPath: conversationConfig.loraPath,
      audioLoraPath: conversationConfig.audioLoraPath,
      speculativeDecodingConfig: conversationConfig.speculativeDecodingConfig)
    defer { litert_lm_session_config_delete(cSessionConfig) }

    let conversationConfigError: (String) -> LiteRTLMError = {
      .engine(.failedToCreateConversationConfig($0))
    }

    let cConversationConfig = try LiteRTLMError.create(
      "litert_lm_conversation_config_create", conversationConfigError
    ) { out in
      litert_lm_conversation_config_create(out)
    }
    defer { litert_lm_conversation_config_delete(cConversationConfig) }

    try LiteRTLMError.check(
      litert_lm_conversation_config_set_session_config(cConversationConfig, cSessionConfig),
      "litert_lm_conversation_config_set_session_config", conversationConfigError)
    if !systemMessageJsonStr.isEmpty {
      try LiteRTLMError.check(
        litert_lm_conversation_config_set_system_message(
          cConversationConfig, systemMessageJsonStr),
        "litert_lm_conversation_config_set_system_message", conversationConfigError)
    }
    if !toolDescriptionJsonStr.isEmpty {
      try LiteRTLMError.check(
        litert_lm_conversation_config_set_tools(cConversationConfig, toolDescriptionJsonStr),
        "litert_lm_conversation_config_set_tools", conversationConfigError)
    }
    if !messagesJsonStr.isEmpty {
      try LiteRTLMError.check(
        litert_lm_conversation_config_set_messages(cConversationConfig, messagesJsonStr),
        "litert_lm_conversation_config_set_messages", conversationConfigError)
    }
    if let chatTemplate = conversationConfig.chatTemplate {
      try LiteRTLMError.check(
        litert_lm_conversation_config_set_prompt_template(cConversationConfig, chatTemplate),
        "litert_lm_conversation_config_set_prompt_template", conversationConfigError)
    }
    if conversationConfig.enableResponseFormat {
      try LiteRTLMError.check(
        litert_lm_conversation_config_set_constraint_provider(
          cConversationConfig, kLiteRtLmConstraintProviderTypeLlGuidance),
        "litert_lm_conversation_config_set_constraint_provider", conversationConfigError)
      try LiteRTLMError.check(
        litert_lm_conversation_config_set_enable_constrained_decoding(cConversationConfig, true),
        "litert_lm_conversation_config_set_enable_constrained_decoding",
        conversationConfigError)
    } else {
      try LiteRTLMError.check(
        litert_lm_conversation_config_set_enable_constrained_decoding(
          cConversationConfig, ExperimentalFlags.enableConversationConstrainedDecoding),
        "litert_lm_conversation_config_set_enable_constrained_decoding",
        conversationConfigError)
    }
    try LiteRTLMError.check(
      litert_lm_conversation_config_set_stream_tool_calls(
        cConversationConfig,
        conversationConfig.enableToolCallStreaming
          && ExperimentalFlags.enableConversationToolCallStreaming,
        ExperimentalFlags.conversationToolCallStreamingChannelName),
      "litert_lm_conversation_config_set_stream_tool_calls", conversationConfigError)
    if let filterChannelContentFromKvCache = ExperimentalFlags.filterChannelContentFromKvCache {
      try LiteRTLMError.check(
        litert_lm_conversation_config_set_filter_channel_content_from_kv_cache(
          cConversationConfig, filterChannelContentFromKvCache),
        "litert_lm_conversation_config_set_filter_channel_content_from_kv_cache",
        conversationConfigError)
    }

    if let thinkingConfig = conversationConfig.thinkingConfig {
      let cThinkingConfig = try LiteRTLMError.create(
        "litert_lm_thinking_config_create", conversationConfigError
      ) { out in
        litert_lm_thinking_config_create(out)
      }
      defer { litert_lm_thinking_config_delete(cThinkingConfig) }
      try LiteRTLMError.check(
        litert_lm_thinking_config_set_enable_thinking(
          cThinkingConfig, thinkingConfig.enableThinking),
        "litert_lm_thinking_config_set_enable_thinking", conversationConfigError)
      try LiteRTLMError.check(
        litert_lm_thinking_config_set_thinking_token_budget(
          cThinkingConfig, Int32(thinkingConfig.thinkingTokenBudget)),
        "litert_lm_thinking_config_set_thinking_token_budget", conversationConfigError)
      try LiteRTLMError.check(
        litert_lm_conversation_config_set_thinking_config(cConversationConfig, cThinkingConfig),
        "litert_lm_conversation_config_set_thinking_config", conversationConfigError)
    }

    let conversationHandle = try LiteRTLMError.create(
      "litert_lm_conversation_create", { .engine(.failedToCreateConversation($0)) }
    ) { out in
      litert_lm_conversation_create(engineHandle, cConversationConfig, out)
    }

    return Conversation(
      handle: conversationHandle,
      toolManager: toolManager,
      automaticToolCalling: conversationConfig.automaticToolCalling,
      engine: self,
      enableResponseFormat: conversationConfig.enableResponseFormat,
      visualTokenBudget: conversationConfig.visualTokenBudget)
  }

  /// Creates a new `Session` from the initialized engine.
  ///
  /// A session is the lower-level alternative to a `Conversation`: it takes raw text, image and
  /// audio inputs and returns raw text, with explicit prefill and decode steps.
  ///
  /// - Parameter config: The configuration for the session. If `nil`, uses the runtime defaults.
  /// - Returns: The created session. It keeps the engine alive until it is closed or deallocated.
  /// - Throws: `LiteRTLMError.engine(.notInitialized)` if the engine is not initialized, or a
  ///   `LiteRTLMError` if the session config can't be applied or the session can't be created.
  public func createSession(with config: SessionConfig? = nil) throws -> Session {
    guard let engineHandle = handle else {
      throw LiteRTLMError.engine(.notInitialized)
    }

    let cSessionConfig = try makeCSessionConfig(
      samplerConfig: config?.samplerConfig,
      loraPath: config?.loraPath,
      audioLoraPath: config?.audioLoraPath,
      speculativeDecodingConfig: config?.speculativeDecodingConfig,
      maxOutputTokens: config?.maxOutputTokens,
      applyPromptTemplate: config?.applyPromptTemplate)
    defer { litert_lm_session_config_delete(cSessionConfig) }

    let sessionHandle = try LiteRTLMError.create(
      "litert_lm_engine_create_session", { .engine(.failedToCreateSession($0)) }
    ) { out in
      litert_lm_engine_create_session(engineHandle, cSessionConfig, out)
    }
    return Session(handle: sessionHandle, engine: self)
  }

  /// Updates whether to enable Metal residency set on GPU at runtime.
  ///
  /// Note: This is an experimental API. To use it, call
  /// `ExperimentalFlags.optIntoExperimentalAPIs()` first.
  ///
  /// - Parameter enable: Whether to enable Metal residency set on GPU.
  /// - Throws: A `LiteRTLMError` if experimental APIs are not opted into, the engine is not
  ///   initialized, or update fails.
  public func updateGPUEnableMetalResidencySet(_ enable: Bool) throws {
    guard ExperimentalFlags.optedIn else {
      logger.error("LiteRTLM: Must opt into experimental APIs before calling this method.")
      throw LiteRTLMError.engine(.notOptedIntoExperimentalAPIs)
    }
    guard let handle else {
      throw LiteRTLMError.engine(.notInitialized)
    }
    let status =
      litert_lm_experimental_engine_update_gpu_enable_metal_residency_set(
        handle, enable)
    guard status == kLiteRtLmStatusOk else {
      let errorMsg = LiteRTLMError.consumeLastError() ?? ""
      throw LiteRTLMError.engine(.failedToUpdateGPUEnableMetalResidencySet(errorMsg))
    }
  }

  deinit {
    if let handle = handle {
      self.handle = nil
      litert_lm_engine_delete(handle)
    }
  }
}

/// Creates a C session config holding the given fields, which are left unset when `nil`. The
/// caller owns the returned config and must release it with `litert_lm_session_config_delete`.
private func makeCSessionConfig(
  samplerConfig: SamplerConfig?,
  loraPath: String?,
  audioLoraPath: String?,
  speculativeDecodingConfig: SpeculativeDecodingConfig?,
  maxOutputTokens: Int? = nil,
  applyPromptTemplate: Bool? = nil
) throws -> OpaquePointer {
  let sessionConfigError: (String) -> LiteRTLMError = {
    .engine(.failedToCreateSessionConfig($0))
  }

  let cSessionConfig = try LiteRTLMError.create(
    "litert_lm_session_config_create", sessionConfigError
  ) { out in
    litert_lm_session_config_create(out)
  }
  do {
    if let samplerConfig = samplerConfig {
      // Only the fields that are set are sent, with an unspecified sampler type, so that the
      // runtime keeps the model's default sampler values for the others.
      let cSamplerParams = try LiteRTLMError.create(
        "litert_lm_sampler_params_create", sessionConfigError
      ) { out in
        litert_lm_sampler_params_create(kLiteRtLmSamplerTypeUnspecified, out)
      }
      defer { litert_lm_sampler_params_delete(cSamplerParams) }

      if let topK = samplerConfig.topK {
        guard let cTopK = Int32(exactly: topK) else {
          throw LiteRTLMError.config(.invalidTopK)
        }
        try LiteRTLMError.check(
          litert_lm_sampler_params_set_top_k(cSamplerParams, cTopK),
          "litert_lm_sampler_params_set_top_k", sessionConfigError)
      }
      if let topP = samplerConfig.topP {
        try LiteRTLMError.check(
          litert_lm_sampler_params_set_top_p(cSamplerParams, topP),
          "litert_lm_sampler_params_set_top_p", sessionConfigError)
      }
      if let temperature = samplerConfig.temperature {
        try LiteRTLMError.check(
          litert_lm_sampler_params_set_temperature(cSamplerParams, temperature),
          "litert_lm_sampler_params_set_temperature", sessionConfigError)
      }
      if let seed = samplerConfig.seed {
        guard let cSeed = Int32(exactly: seed) else {
          throw sessionConfigError("seed must be in \(Int32.min)...\(Int32.max)")
        }
        try LiteRTLMError.check(
          litert_lm_sampler_params_set_seed(cSamplerParams, cSeed),
          "litert_lm_sampler_params_set_seed", sessionConfigError)
      }

      try LiteRTLMError.check(
        litert_lm_session_config_set_sampler_params(cSessionConfig, cSamplerParams),
        "litert_lm_session_config_set_sampler_params", sessionConfigError)
    }

    if let loraPath = loraPath {
      let status = litert_lm_session_config_set_lora_path(cSessionConfig, loraPath)
      guard status == kLiteRtLmStatusOk else {
        let errorMsg = LiteRTLMError.consumeLastError() ?? ""
        throw LiteRTLMError.engine(.failedToSetLoraPath(errorMsg))
      }
    }

    if let audioLoraPath = audioLoraPath {
      let status = litert_lm_session_config_set_audio_lora_path(cSessionConfig, audioLoraPath)
      guard status == kLiteRtLmStatusOk else {
        let errorMsg = LiteRTLMError.consumeLastError() ?? ""
        throw LiteRTLMError.engine(.failedToSetAudioLoraPath(errorMsg))
      }
    }

    if let speculativeDecodingConfig = speculativeDecodingConfig {
      let cSpeculativeDecodingConfig = try makeCSpeculativeDecodingConfig(
        speculativeDecodingConfig, sessionConfigError)
      defer { litert_lm_speculative_decoding_config_delete(cSpeculativeDecodingConfig) }
      try LiteRTLMError.check(
        litert_lm_session_config_set_speculative_decoding_config(
          cSessionConfig, cSpeculativeDecodingConfig),
        "litert_lm_session_config_set_speculative_decoding_config", sessionConfigError)
    }

    if let maxOutputTokens = maxOutputTokens {
      // `SessionConfig.init` ensures that `maxOutputTokens` fits in an `Int32`.
      try LiteRTLMError.check(
        litert_lm_session_config_set_max_output_tokens(cSessionConfig, Int32(maxOutputTokens)),
        "litert_lm_session_config_set_max_output_tokens", sessionConfigError)
    }

    if let applyPromptTemplate = applyPromptTemplate {
      try LiteRTLMError.check(
        litert_lm_session_config_set_apply_prompt_template(cSessionConfig, applyPromptTemplate),
        "litert_lm_session_config_set_apply_prompt_template", sessionConfigError)
    }
  } catch {
    litert_lm_session_config_delete(cSessionConfig)
    throw error
  }
  return cSessionConfig
}

/// Creates a C speculative decoding config holding the fields of `config`. The caller owns the
/// returned config and must release it with `litert_lm_speculative_decoding_config_delete`.
private func makeCSpeculativeDecodingConfig(
  _ config: SpeculativeDecodingConfig, _ makeError: (String) -> LiteRTLMError
) throws -> OpaquePointer {
  let cConfig = try LiteRTLMError.create(
    "litert_lm_speculative_decoding_config_create", makeError
  ) { out in
    litert_lm_speculative_decoding_config_create(out)
  }
  do {
    if let mode = config.mode {
      try LiteRTLMError.check(
        litert_lm_speculative_decoding_config_set_mode(cConfig, mode.cValue),
        "litert_lm_speculative_decoding_config_set_mode", makeError)
    }
    if let lenience = config.lenience {
      try LiteRTLMError.check(
        litert_lm_speculative_decoding_config_set_lenience(cConfig, lenience),
        "litert_lm_speculative_decoding_config_set_lenience", makeError)
    }
  } catch {
    litert_lm_speculative_decoding_config_delete(cConfig)
    throw error
  }
  return cConfig
}
