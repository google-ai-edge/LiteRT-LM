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

extension ResponseFormat.FormatType {
  var cConstraintType: LiteRtLmConstraintType {
    switch self {
    case .regex:
      return kLiteRtLmConstraintTypeRegex
    case .jsonObject:
      return kLiteRtLmConstraintTypeJsonSchema
    }
  }
}

typealias CConversationHandle = OpaquePointer

private let logger = Logger(
  subsystem: "com.google.odml.litertlm.swift",
  category: "Conversation"
)

let recurringToolCallLimit = 25

/// Serializes native calls and keeps the pointer alive through the last stream callback.
final class ConversationHandle: @unchecked Sendable {
  private let stateLock = NSLock()
  private let callLock = NSLock()
  private let streams = DispatchGroup()
  private let deletion = DispatchGroup()
  private var handle: CConversationHandle?
  private var didCancel = false
  private var activeTurnCount = 0

  init(_ handle: CConversationHandle) {
    self.handle = handle
    deletion.enter()
  }

  // Read under stateLock. A cancelled pointer is owned solely for deletion.
  private var admitsWork: Bool { handle != nil && !didCancel }

  var isAlive: Bool {
    stateLock.lock()
    defer { stateLock.unlock() }
    return admitsWork
  }

  var wasCancelled: Bool {
    stateLock.lock()
    defer { stateLock.unlock() }
    return didCancel
  }

  func withHandle<T>(_ body: (CConversationHandle) throws -> T) throws -> T {
    callLock.lock()
    defer { callLock.unlock() }
    stateLock.lock()
    let handle = admitsWork ? self.handle : nil
    stateLock.unlock()
    guard let handle else { throw LiteRTLMError.conversation(.notAlive) }
    return try body(handle)
  }

  // Checks and claims the turn under stateLock without waiting on callLock so concurrent
  // callers fail fast with `.turnInProgress`.
  func beginExclusiveTurn() throws {
    stateLock.lock()
    defer { stateLock.unlock() }
    guard admitsWork else { throw LiteRTLMError.conversation(.notAlive) }
    guard activeTurnCount == 0 else { throw LiteRTLMError.conversation(.turnInProgress) }
    activeTurnCount += 1
  }

  func endTurn() {
    stateLock.lock()
    precondition(activeTurnCount > 0, "Unbalanced endTurn() call.")
    activeTurnCount -= 1
    stateLock.unlock()
  }

  func startStream(_ start: (CConversationHandle) throws -> Void) throws {
    try withHandle { handle in
      streams.enter()
      do {
        try start(handle)
      } catch {
        endStream()
        throw error
      }
    }
  }

  func endStream() {
    streams.leave()
  }

  // Called under callLock, after any admitted blocking send or stream registration.
  private func cancelActiveStream(_ handle: CConversationHandle) throws {
    guard !wasCancelled, streams.wait(timeout: .now()) == .timedOut else { return }
    try LiteRTLMError.check(
      litert_lm_conversation_cancel_process(handle), "litert_lm_conversation_cancel_process",
      { .conversation(.invalidResponse($0)) })
    stateLock.lock()
    didCancel = true
    stateLock.unlock()
  }

  func cancel() throws {
    guard isAlive else { throw LiteRTLMError.conversation(.notAlive) }
    guard streams.wait(timeout: .now()) == .timedOut else { return }
    try withHandle(cancelActiveStream)
  }

  enum CloseWait {
    case nativeCall, terminal, deletion
  }

  func close(
    willWait: (CloseWait) -> Void = { _ in },
    delete: (CConversationHandle) -> Void = litert_lm_conversation_delete
  ) {
    stateLock.lock()
    let handle = self.handle
    self.handle = nil
    stateLock.unlock()
    guard let handle else {
      willWait(.deletion)
      deletion.wait()
      return
    }

    willWait(.nativeCall)
    callLock.lock()
    try? cancelActiveStream(handle)
    callLock.unlock()

    // A pending prefill callback can still use this conversation to schedule decode.
    willWait(.terminal)
    streams.wait()
    delete(handle)
    deletion.leave()
  }
}

/// Represents a conversation with the LiteRT-LM model.
///
/// Example usage:
/// ```swift
/// // Assuming 'engine' is an instance of Engine
/// let conversation = try await engine.createConversation()
///
/// // Send a message and get the response.
/// let response = try conversation.sendMessage(Message("Hello world"))
///
/// // Send a message async with response chunks as AsyncThrowingStream. The last chunk has no
/// // content and ends the turn.
/// for try await chunk in conversation.sendMessageStream(Message("Hello world")) {
///   if let finishReason = chunk.finishReason {
///     print("Turn ended: \(finishReason)")
///   } else {
///     print(chunk.toString)
///   }
/// }
/// conversation.close()
/// ```
///
/// This class facilitates interaction with the LiteRT-LM model by handling message sending and
/// response reception.
public final class Conversation: Sendable {
  private let logger = Logger(
    subsystem: "com.google.ai.edge.litertlm.swift",
    category: "Conversation"
  )

  let nativeHandle: ConversationHandle
  private let toolManager: ToolManager
  fileprivate let automaticToolCalling: Bool
  private let engine: Engine
  private let enableResponseFormat: Bool
  private let visualTokenBudget: Int32?

  /// Whether the conversation is alive and ready to be used.
  public var isAlive: Bool {
    return nativeHandle.isAlive
  }

  init(
    handle: CConversationHandle, toolManager: ToolManager, automaticToolCalling: Bool = true,
    engine: Engine, enableResponseFormat: Bool = false, visualTokenBudget: Int32? = nil
  ) {
    self.nativeHandle = ConversationHandle(handle)
    self.toolManager = toolManager
    self.automaticToolCalling = automaticToolCalling
    self.engine = engine
    self.enableResponseFormat = enableResponseFormat
    self.visualTokenBudget = visualTokenBudget
  }

  deinit {
    close()
  }

  /// Releases the native session synchronously so the engine can create another conversation.
  ///
  /// Waits for a running native `sendMessage` call to return. For an active stream, requests
  /// cancellation, drains the registered native callbacks even if cancellation misses the turn,
  /// and deletes the native conversation once. An admitted Swift tool or a buffered stream
  /// consumer can still be finishing when close returns. Never call this method from a native
  /// callback on the same engine. Close from the stream consumer or another thread.
  /// After closing, `isAlive` is false. Calling `close()` again has no effect.
  public func close() {
    nativeHandle.close()
  }

  /// Clones the conversation, copying its state so the new conversation can be used
  /// independently.
  ///
  /// - Returns: A new `Conversation` instance with the same message history, KV cache state, and
  ///   configuration.
  /// - Throws: A `LiteRTLMError` if the conversation is not alive or cloning fails.
  public func clone() throws -> Conversation {
    let clonedHandle = try nativeHandle.withHandle { handle in
      try LiteRTLMError.create(
        "litert_lm_conversation_clone", { .conversation(.invalidResponse($0)) }
      ) { out in
        litert_lm_conversation_clone(handle, out)
      }
    }
    return Conversation(
      handle: clonedHandle,
      toolManager: self.toolManager,
      automaticToolCalling: self.automaticToolCalling,
      engine: self.engine,
      enableResponseFormat: self.enableResponseFormat,
      visualTokenBudget: self.visualTokenBudget
    )
  }

  private func shouldApplyResponseFormat(
    _ responseFormat: ResponseFormat?,
    forMessageDict messageDict: [String: Any]
  ) -> Bool {
    guard responseFormat != nil else { return false }
    let isToolResponse = (messageDict["role"] as? String) == "tool"
    if automaticToolCalling && toolManager.toolsJsonDescription != "[]" && !isToolResponse {
      return false
    }
    return true
  }

  /// Sends a message to the model and returns the response. This is a synchronous call.
  ///
  /// - Parameter message: The message to send to the model.
  /// - Parameter extraContext: The extra context to send to the model.
  /// - Parameter repetitionPenaltyConfig: Optional configuration for repetition penalty.
  /// - Parameter noRepeatNgramConfig: Optional configuration for no repeat ngram penalty.
  /// - Parameter maxOutputTokens: Optional maximum number of tokens to generate per response. For
  ///   thinking models, both thinking (reasoning) tokens and the final response tokens count
  ///   towards this limit.
  /// - Parameter thinkingConfig: Optional configuration for thinking/reasoning generation.
  /// - Parameter responseFormat: Optional response format for constrained decoding.
  /// - Parameter toolChoice: Optional choice of whether and which tools the model may call for this
  ///   message. It is only used if the conversation has tools and was created with
  ///   `ExperimentalFlags.enableConversationConstrainedDecoding` set to true.
  /// - Parameter hasPendingMessage: Whether more messages follow before a response is generated.
  ///   When `true`, only prefills the message into the KV cache and skips decoding, returning a
  ///   content-less `Message` whose `finishReason` is `"appended"`. Passing `false` (the default)
  ///   on a subsequent call appends the final message (or an empty text message such as
  ///   `Message("")`) and triggers decoding. Requires a prompt template that supports single-turn
  ///   rendering (multi-prefill).
  /// - Returns: The model's response message. Its `finishReason` and `executorStats` tell how the
  ///   turn ended; with automatic tool calling, they're from the last round. When
  ///   `hasPendingMessage` is `true`, returns a content-less message with
  ///   `finishReason == "appended"`.
  /// - Throws: A `LiteRTLMError` if the conversation is not alive, another turn (`sendMessage` or
  ///   `sendMessageStream`) is already in progress (`.conversation(.turnInProgress)`), sending the
  ///   message fails, or the model returns an invalid response.
  public func sendMessage(
    _ message: Message,
    extraContext: [String: Any]? = nil,
    repetitionPenaltyConfig: RepetitionPenaltyConfig? = nil,
    noRepeatNgramConfig: NoRepeatNgramConfig? = nil,
    suppressTokensConfig: SuppressTokensConfig? = nil,
    maxOutputTokens: Int? = nil,
    thinkingConfig: ThinkingConfig? = nil,
    responseFormat: ResponseFormat? = nil,
    toolChoice: ToolChoice? = nil,
    hasPendingMessage: Bool = false
  ) async throws -> Message {
    guard isAlive else { throw LiteRTLMError.conversation(.notAlive) }

    if responseFormat != nil && !enableResponseFormat {
      throw LiteRTLMError.conversation(.responseFormatNotEnabled)
    }

    try nativeHandle.beginExclusiveTurn()
    defer { nativeHandle.endTurn() }

    var currentMessageJson: [String: Any] = message.toJson

    for i in 0..<recurringToolCallLimit {
      let (responseJson, responseString) = try attemptSendMessage(
        messageJson: currentMessageJson,
        extraContext: extraContext,
        repetitionPenaltyConfig: repetitionPenaltyConfig,
        noRepeatNgramConfig: noRepeatNgramConfig,
        suppressTokensConfig: suppressTokensConfig,
        maxOutputTokens: maxOutputTokens,
        thinkingConfig: i == 0 ? thinkingConfig : nil,
        responseFormat: responseFormat,
        // The tool choice applies to the first message only, to avoid endless recursive tool
        // calls (e.g. with `.required()`). For finer control, disable automatic tool calling.
        toolChoice: i == 0 ? toolChoice : nil,
        hasPendingMessage: i == 0 ? hasPendingMessage : false
      )

      if hasPendingMessage {
        guard responseJson["finish_reason"] is String else {
          throw LiteRTLMError.conversation(.invalidResponse(responseString))
        }
        return try Conversation.jsonToMessage(responseString)
      }

      guard let toolCalls = responseJson["tool_calls"] as? [[String: Any]] else {
        if responseJson["content"] != nil || responseJson["channels"] != nil
          || responseJson["finish_reason"] is String
        {
          return try Conversation.jsonToMessage(responseString)
        } else {
          throw LiteRTLMError.conversation(.invalidResponse(responseString))
        }
      }
      if !automaticToolCalling {
        return try Conversation.jsonToMessage(responseString)
      }
      currentMessageJson = try await handleToolCalls(toolCalls)
    }
    throw LiteRTLMError.conversation(
      .recurringToolCallLimitExceeded(limit: recurringToolCallLimit))
  }

  private static func serializeJsonDictionary(
    _ dictionary: [String: Any],
    orThrow makeError: () -> LiteRTLMError
  ) throws -> String {
    guard JSONSerialization.isValidJSONObject(dictionary),
      let data = try? JSONSerialization.data(withJSONObject: dictionary),
      let jsonString = String(data: data, encoding: .utf8)
    else {
      throw makeError()
    }
    return jsonString
  }

  private static func serializeMessageAndExtraContext(
    messageJson: [String: Any],
    extraContext: [String: Any]?
  ) throws -> (messageString: String, extraContextString: String?) {
    let messageString = try serializeJsonDictionary(messageJson) {
      .conversation(.failedToSerializeMessage)
    }
    let extraContextString: String?
    if let extraContext, !extraContext.isEmpty {
      extraContextString = try serializeJsonDictionary(extraContext) {
        .conversation(.invalidJson("Failed to serialize extraContext to JSON."))
      }
    } else {
      extraContextString = nil
    }
    return (messageString, extraContextString)
  }

  private func attemptSendMessage(
    messageJson: [String: Any],
    extraContext: [String: Any]?,
    repetitionPenaltyConfig: RepetitionPenaltyConfig? = nil,
    noRepeatNgramConfig: NoRepeatNgramConfig? = nil,
    suppressTokensConfig: SuppressTokensConfig? = nil,
    maxOutputTokens: Int? = nil,
    thinkingConfig: ThinkingConfig? = nil,
    responseFormat: ResponseFormat? = nil,
    toolChoice: ToolChoice? = nil,
    hasPendingMessage: Bool = false
  ) throws
    -> (responseJson: [String: Any], responseString: String)
  {
    let (messageString, extraContextString) = try Self.serializeMessageAndExtraContext(
      messageJson: messageJson,
      extraContext: extraContext
    )
    let optionalArgs = try makeOptionalArgs(
      forMessageDict: messageJson,
      repetitionPenaltyConfig: repetitionPenaltyConfig,
      noRepeatNgramConfig: noRepeatNgramConfig,
      suppressTokensConfig: suppressTokensConfig,
      maxOutputTokens: maxOutputTokens,
      thinkingConfig: thinkingConfig,
      responseFormat: responseFormat,
      toolChoice: toolChoice,
      hasPendingMessage: hasPendingMessage
    )
    defer { litert_lm_conversation_optional_args_delete(optionalArgs) }

    let responseError: (String) -> LiteRTLMError = { .conversation(.invalidResponse($0)) }
    let responsePtr = try nativeHandle.withHandle { handle in
      try LiteRTLMError.create(
        "litert_lm_conversation_send_message", conversationSendError
      ) { out in
        litert_lm_conversation_send_message(
          handle, messageString, extraContextString, optionalArgs, out)
      }
    }
    // Delete the response pointer at the end of each iteration. Handled by defer block.
    let responsePtrRef = responsePtr
    defer { litert_lm_json_response_delete(responsePtrRef) }

    let responseChars: UnsafePointer<CChar>? = try LiteRTLMError.get(
      nil, "litert_lm_json_response_get_string", responseError
    ) { litert_lm_json_response_get_string(responsePtr, $0) }
    guard let responseChars else {
      throw LiteRTLMError.conversation(
        .invalidResponse(
          LiteRTLMError.nullOutputDetails("litert_lm_json_response_get_string", "string")))
    }
    let responseString = String(cString: responseChars)

    guard let responseData = responseString.data(using: .utf8),
      let responseJson = try JSONSerialization.jsonObject(with: responseData) as? [String: Any]
    else {
      throw LiteRTLMError.conversation(.invalidJson("Failed to parse native response JSON."))
    }
    return (responseJson, responseString)
  }

  /// Creates native optional args for a single `send_message` call and applies the given settings.
  ///
  /// - Parameters:
  ///   - messageJson: The message being sent, used to decide whether `responseFormat` applies.
  ///   - repetitionPenaltyConfig: Optional configuration for repetition penalty.
  ///   - noRepeatNgramConfig: Optional configuration for no-repeat n-gram.
  ///   - suppressTokensConfig: Optional configuration for suppressed tokens.
  ///   - maxOutputTokens: Optional maximum number of output tokens.
  ///   - thinkingConfig: Optional configuration for thinking/reasoning generation.
  ///   - responseFormat: Optional response format for constrained decoding.
  ///   - toolChoice: Optional choice of whether and which tools the model may call.
  ///   - hasPendingMessage: Whether to prefill only and skip the decode stage.
  /// - Returns: The native optional args handle. The caller must delete it with
  ///   `litert_lm_conversation_optional_args_delete`.
  /// - Throws: A `LiteRTLMError` if creating the optional args or any native setter fails. The
  ///   optional args are deleted before the error is thrown.
  private func makeOptionalArgs(
    forMessageDict messageJson: [String: Any],
    repetitionPenaltyConfig: RepetitionPenaltyConfig?,
    noRepeatNgramConfig: NoRepeatNgramConfig?,
    suppressTokensConfig: SuppressTokensConfig?,
    maxOutputTokens: Int?,
    thinkingConfig: ThinkingConfig?,
    responseFormat: ResponseFormat?,
    toolChoice: ToolChoice?,
    hasPendingMessage: Bool = false
  ) throws -> OpaquePointer {
    let optionalArgsError: (String) -> LiteRTLMError = { .conversation(.invalidResponse($0)) }
    let optionalArgs = try LiteRTLMError.create(
      "litert_lm_conversation_optional_args_create", optionalArgsError
    ) { out in
      litert_lm_conversation_optional_args_create(out)
    }
    do {
      if let visualTokenBudget = self.visualTokenBudget ?? ExperimentalFlags.visualTokenBudget {
        try LiteRTLMError.check(
          litert_lm_conversation_optional_args_set_visual_token_budget(
            optionalArgs, Int32(visualTokenBudget)),
          "litert_lm_conversation_optional_args_set_visual_token_budget", optionalArgsError)
      }
      if let repetitionPenaltyConfig = repetitionPenaltyConfig {
        let cRepetitionPenaltyConfig = try LiteRTLMError.create(
          "litert_lm_repetition_penalty_config_create", optionalArgsError
        ) { out in
          litert_lm_repetition_penalty_config_create(out)
        }
        defer { litert_lm_repetition_penalty_config_delete(cRepetitionPenaltyConfig) }

        if let repetitionPenalty = repetitionPenaltyConfig.repetitionPenalty {
          try LiteRTLMError.check(
            litert_lm_repetition_penalty_config_set_repetition_penalty(
              cRepetitionPenaltyConfig, repetitionPenalty),
            "litert_lm_repetition_penalty_config_set_repetition_penalty", optionalArgsError)
        }
        if let presencePenalty = repetitionPenaltyConfig.presencePenalty {
          try LiteRTLMError.check(
            litert_lm_repetition_penalty_config_set_presence_penalty(
              cRepetitionPenaltyConfig, presencePenalty),
            "litert_lm_repetition_penalty_config_set_presence_penalty", optionalArgsError)
        }
        if let frequencyPenalty = repetitionPenaltyConfig.frequencyPenalty {
          try LiteRTLMError.check(
            litert_lm_repetition_penalty_config_set_frequency_penalty(
              cRepetitionPenaltyConfig, frequencyPenalty),
            "litert_lm_repetition_penalty_config_set_frequency_penalty", optionalArgsError)
        }
        if let windowSize = repetitionPenaltyConfig.windowSize {
          try LiteRTLMError.check(
            litert_lm_repetition_penalty_config_set_window_size(
              cRepetitionPenaltyConfig, Int32(windowSize)),
            "litert_lm_repetition_penalty_config_set_window_size", optionalArgsError)
        }
        try LiteRTLMError.check(
          litert_lm_conversation_optional_args_set_repetition_penalty_config(
            optionalArgs, cRepetitionPenaltyConfig),
          "litert_lm_conversation_optional_args_set_repetition_penalty_config", optionalArgsError)
      }
      if let noRepeatNgramConfig = noRepeatNgramConfig {
        let cNoRepeatNgramConfig = try LiteRTLMError.create(
          "litert_lm_no_repeat_ngram_config_create", optionalArgsError
        ) { out in
          litert_lm_no_repeat_ngram_config_create(out)
        }
        defer { litert_lm_no_repeat_ngram_config_delete(cNoRepeatNgramConfig) }

        if let noRepeatNgramSize = noRepeatNgramConfig.noRepeatNgramSize {
          try LiteRTLMError.check(
            litert_lm_no_repeat_ngram_config_set_no_repeat_ngram_size(
              cNoRepeatNgramConfig, Int32(noRepeatNgramSize)),
            "litert_lm_no_repeat_ngram_config_set_no_repeat_ngram_size", optionalArgsError)
        }
        if let windowSize = noRepeatNgramConfig.windowSize {
          try LiteRTLMError.check(
            litert_lm_no_repeat_ngram_config_set_window_size(
              cNoRepeatNgramConfig, Int32(windowSize)),
            "litert_lm_no_repeat_ngram_config_set_window_size", optionalArgsError)
        }
        try LiteRTLMError.check(
          litert_lm_conversation_optional_args_set_no_repeat_ngram_config(
            optionalArgs, cNoRepeatNgramConfig),
          "litert_lm_conversation_optional_args_set_no_repeat_ngram_config", optionalArgsError)
      }
      if let suppressTokens = suppressTokensConfig?.suppressTokens, !suppressTokens.isEmpty {
        let cSuppressTokensConfig = try LiteRTLMError.create(
          "litert_lm_suppress_tokens_config_create", optionalArgsError
        ) { out in
          litert_lm_suppress_tokens_config_create(out)
        }
        defer { litert_lm_suppress_tokens_config_delete(cSuppressTokensConfig) }

        let cTokens = suppressTokens.map { Int32($0) }
        let suppressTokensStatus = cTokens.withUnsafeBufferPointer { buffer in
          litert_lm_suppress_tokens_config_set_suppress_tokens(
            cSuppressTokensConfig, buffer.baseAddress, buffer.count)
        }
        try LiteRTLMError.check(
          suppressTokensStatus, "litert_lm_suppress_tokens_config_set_suppress_tokens",
          optionalArgsError)
        try LiteRTLMError.check(
          litert_lm_conversation_optional_args_set_suppress_tokens_config(
            optionalArgs, cSuppressTokensConfig),
          "litert_lm_conversation_optional_args_set_suppress_tokens_config", optionalArgsError)
      }
      if let maxOutputTokens = maxOutputTokens {
        try LiteRTLMError.check(
          litert_lm_conversation_optional_args_set_max_output_tokens(
            optionalArgs, Int32(maxOutputTokens)),
          "litert_lm_conversation_optional_args_set_max_output_tokens", optionalArgsError)
      }
      if let thinkingConfig = thinkingConfig {
        let cThinkingConfig = try LiteRTLMError.create(
          "litert_lm_thinking_config_create", optionalArgsError
        ) { out in
          litert_lm_thinking_config_create(out)
        }
        defer { litert_lm_thinking_config_delete(cThinkingConfig) }
        try LiteRTLMError.check(
          litert_lm_thinking_config_set_enable_thinking(
            cThinkingConfig, thinkingConfig.enableThinking),
          "litert_lm_thinking_config_set_enable_thinking", optionalArgsError)
        try LiteRTLMError.check(
          litert_lm_thinking_config_set_thinking_token_budget(
            cThinkingConfig, Int32(thinkingConfig.thinkingTokenBudget)),
          "litert_lm_thinking_config_set_thinking_token_budget", optionalArgsError)
        try LiteRTLMError.check(
          litert_lm_conversation_optional_args_set_thinking_config(optionalArgs, cThinkingConfig),
          "litert_lm_conversation_optional_args_set_thinking_config", optionalArgsError)
      }
      if let responseFormat = responseFormat,
        shouldApplyResponseFormat(responseFormat, forMessageDict: messageJson)
      {
        try LiteRTLMError.check(
          litert_lm_conversation_optional_args_set_constraint(
            optionalArgs, responseFormat.type.cConstraintType, responseFormat.schemaOrPattern),
          "litert_lm_conversation_optional_args_set_constraint", optionalArgsError)
      }
      if let toolChoice = toolChoice {
        let toolChoiceJson = try toolChoice.jsonString()
        try LiteRTLMError.check(
          litert_lm_conversation_optional_args_set_tool_choice(optionalArgs, toolChoiceJson),
          "litert_lm_conversation_optional_args_set_tool_choice", optionalArgsError)
      }
      if hasPendingMessage {
        try LiteRTLMError.check(
          litert_lm_conversation_optional_args_set_has_pending_message(optionalArgs, true),
          "litert_lm_conversation_optional_args_set_has_pending_message", optionalArgsError)
      }
      return optionalArgs
    } catch {
      litert_lm_conversation_optional_args_delete(optionalArgs)
      throw error
    }
  }

  fileprivate func handleToolCalls(_ toolCalls: [[String: Any]]) async throws -> [String: Any] {
    var toolResponses: [[String: Any]] = []

    for toolCall in toolCalls {
      guard let function = toolCall["function"] as? [String: Any],
        let name = function["name"] as? String,
        let argsObject = function["arguments"] as? [String: Any]
      else {
        continue
      }
      // Admit each tool separately. A previous tool may have suspended across cancellation.
      try nativeHandle.withHandle { _ in }
      do {
        let result = try await toolManager.execute(name: name, arguments: argsObject)

        toolResponses.append([
          "type": "tool_response",
          "name": name,
          "response": result,
        ])
      } catch {
        throw LiteRTLMError.conversation(.toolExecutionError(name: name, error: "\(error)"))
      }
    }

    return ["role": "tool", "content": toolResponses]
  }

  /// Sends a message to the model and returns an async stream of response chunks.
  ///
  /// - Parameter message: The message to send.
  /// - Parameter extraContext: The extra context to send to the model.
  /// - Parameter repetitionPenaltyConfig: Optional configuration for repetition penalty.
  /// - Parameter maxOutputTokens: Optional maximum number of tokens to generate per response. For
  ///   thinking models, both thinking (reasoning) tokens and the final response tokens count
  ///   towards this limit.
  /// - Parameter thinkingConfig: Optional configuration for thinking/reasoning generation.
  /// - Parameter responseFormat: Optional response format for constrained decoding.
  /// - Parameter toolChoice: Optional choice of whether and which tools the model may call for this
  ///   message. It is only used if the conversation has tools and was created with
  ///   `ExperimentalFlags.enableConversationConstrainedDecoding` set to true.
  /// - Parameter hasPendingMessage: Whether more messages follow before a response is generated.
  ///   When `true`, only prefills the message into the KV cache and skips decoding, yielding a
  ///   single content-less end-of-turn `Message` whose `finishReason` is `"appended"`. Passing
  ///   `false` (the default) on a subsequent call appends the final message (or an empty text
  ///   message such as `Message("")`) and streams the response. Requires a prompt template that
  ///   supports single-turn rendering (multi-prefill).
  /// - Returns: An async throwing stream of `Message` chunks. The last element has no content; its
  ///   `finishReason` and `executorStats` tell how the turn ended (with automatic tool calling,
  ///   only the last round's; when `hasPendingMessage` is `true`, it is the only element and its
  ///   `finishReason` is `"appended"`). A turn that fails throws a `LiteRTLMError` (for example,
  ///   `.conversation(.notAlive)` if closed, or `.conversation(.turnInProgress)` if another
  ///   `sendMessage` or `sendMessageStream` turn is already in flight) and has no such element; a
  ///   turn cancelled with `cancel()` or `close()` throws `LiteRTLMError.conversation(.cancelled)`.
  public func sendMessageStream(
    _ message: Message,
    extraContext: [String: Any]? = nil,
    repetitionPenaltyConfig: RepetitionPenaltyConfig? = nil,
    noRepeatNgramConfig: NoRepeatNgramConfig? = nil,
    suppressTokensConfig: SuppressTokensConfig? = nil,
    maxOutputTokens: Int? = nil,
    thinkingConfig: ThinkingConfig? = nil,
    responseFormat: ResponseFormat? = nil,
    toolChoice: ToolChoice? = nil,
    hasPendingMessage: Bool = false
  ) -> AsyncThrowingStream<Message, Error> {
    return AsyncThrowingStream { continuation in
      do {
        guard isAlive else { throw LiteRTLMError.conversation(.notAlive) }
        if responseFormat != nil && !enableResponseFormat {
          throw LiteRTLMError.conversation(.responseFormatNotEnabled)
        }
        let messageJson: [String: Any] = message.toJson
        let context = StreamContext(
          continuation: continuation,
          conversation: self,
          repetitionPenaltyConfig: repetitionPenaltyConfig,
          noRepeatNgramConfig: noRepeatNgramConfig,
          suppressTokensConfig: suppressTokensConfig,
          maxOutputTokens: maxOutputTokens,
          responseFormat: responseFormat,
          extraContext: extraContext,
          thinkingConfig: thinkingConfig
        )

        try self.sendToStream(
          messageJson: messageJson,
          extraContext: extraContext,
          repetitionPenaltyConfig: repetitionPenaltyConfig,
          noRepeatNgramConfig: noRepeatNgramConfig,
          suppressTokensConfig: suppressTokensConfig,
          maxOutputTokens: maxOutputTokens,
          thinkingConfig: thinkingConfig,
          responseFormat: responseFormat,
          toolChoice: toolChoice,
          hasPendingMessage: hasPendingMessage,
          context: context
        )
      } catch {
        continuation.finish(throwing: error)
      }
    }
  }

  /// Sends a message to the model and handles the response via a streaming callback.
  ///
  /// This function is used internally by `sendMessageStream` and for handling subsequent tool call
  /// responses within the stream.
  ///
  /// - Parameters:
  ///   - messageJson: The message to send, represented as a JSON dictionary.
  ///   - extraContext: The extra context to send to the model.
  ///   - repetitionPenaltyConfig: Optional configuration for repetition penalty.
  ///   - thinkingConfig: Optional configuration for thinking/reasoning generation.
  ///   - maxOutputTokens: Optional maximum number of output tokens.
  ///   - toolChoice: Optional choice of whether and which tools the model may call.
  ///   - hasPendingMessage: Whether to prefill only and skip the decode stage.
  ///   - context: The `StreamContext` containing the `AsyncThrowingStream.Continuation` and other
  ///     state for the streaming process.
  /// - Throws: A `LiteRTLMError` if the message fails to send or the response is invalid. native
  ///   `send_message_stream` call fails.
  func sendToStream(
    messageJson: [String: Any],
    extraContext: [String: Any]? = nil,
    repetitionPenaltyConfig: RepetitionPenaltyConfig? = nil,
    noRepeatNgramConfig: NoRepeatNgramConfig? = nil,
    suppressTokensConfig: SuppressTokensConfig? = nil,
    maxOutputTokens: Int? = nil,
    thinkingConfig: ThinkingConfig? = nil,
    responseFormat: ResponseFormat? = nil,
    toolChoice: ToolChoice? = nil,
    hasPendingMessage: Bool = false,
    context: StreamContext
  ) throws {
    let startedTurn = try context.beginTurn()
    do {
      let (messageString, extraContextString) = try Self.serializeMessageAndExtraContext(
        messageJson: messageJson,
        extraContext: extraContext
      )

      let optionalArgs = try makeOptionalArgs(
        forMessageDict: messageJson,
        repetitionPenaltyConfig: repetitionPenaltyConfig,
        noRepeatNgramConfig: noRepeatNgramConfig,
        suppressTokensConfig: suppressTokensConfig,
        maxOutputTokens: maxOutputTokens,
        thinkingConfig: thinkingConfig,
        responseFormat: responseFormat,
        toolChoice: toolChoice,
        hasPendingMessage: hasPendingMessage
      )
      defer { litert_lm_conversation_optional_args_delete(optionalArgs) }

      try nativeHandle.startStream { handle in
        let contextPtr = Unmanaged.passRetained(context).toOpaque()

        let status = litert_lm_conversation_send_message_stream(
          handle,
          messageString,
          extraContextString,
          optionalArgs,
          streamCallback,
          contextPtr
        )

        guard status == kLiteRtLmStatusOk else {
          Unmanaged<StreamContext>.fromOpaque(contextPtr).release()
          let errorMsg = LiteRTLMError.consumeLastError() ?? ""
          throw LiteRTLMError.conversation(
            .failedToStartStream(status: Int(status.rawValue), message: errorMsg))
        }
      }
    } catch {
      if startedTurn { context.endTurn() }
      throw error
    }
  }

  /// Requests cancellation of a registered native inference stream.
  ///
  /// Does nothing when idle, during a lone blocking send, or while only a Swift tool is running
  /// between native rounds. In that interval the tool may continue into another round. Call
  /// `close()` to prevent further admissions.
  ///
  /// The cancelled stream throws `LiteRTLMError.conversation(.cancelled)`, whose `statusCode` is
  /// `.cancelled`. After a successful native cancellation, only `close()` is allowed. The
  /// conversation reports `isAlive == false` and new operations throw
  /// `LiteRTLMError.conversation(.notAlive)`.
  public func cancel() throws {
    try nativeHandle.cancel()
  }

  /// Renders the message into a string for testing and logging.
  ///
  /// This function does not need to be called for actual message sending, as the `sendMessage` and
  /// `sendMessageStream` functions will handle rendering internally.
  ///
  /// - Parameter message: The message to render.
  /// - Returns: The rendered message string.
  /// - Throws: A `LiteRTLMError` if the conversation is not alive, serializing fails, or rendering fails.
  public func renderMessageIntoString(_ message: Message) throws -> String {
    guard isAlive else { throw LiteRTLMError.conversation(.notAlive) }
    let messageString = try Self.serializeJsonDictionary(message.toJson) {
      .conversation(.failedToSerializeMessage)
    }

    return try nativeHandle.withHandle { handle in
      let renderError: (String) -> LiteRTLMError = { .conversation(.invalidResponse($0)) }
      let cString: UnsafePointer<CChar>? = try LiteRTLMError.get(
        nil, "litert_lm_conversation_render_message_to_string", renderError
      ) { litert_lm_conversation_render_message_to_string(handle, messageString, $0) }
      guard let cString else {
        throw LiteRTLMError.conversation(
          .invalidResponse(
            LiteRTLMError.nullOutputDetails(
              "litert_lm_conversation_render_message_to_string", "string")))
      }
      return String(cString: cString)
    }
  }

  /// Renders the preface into a string for testing and logging.
  ///
  /// - Returns: The rendered preface string.
  /// - Throws: A `LiteRTLMError` if the conversation is not alive, or rendering fails.
  public func renderPrefaceIntoString() throws -> String {
    return try nativeHandle.withHandle { handle in
      let renderError: (String) -> LiteRTLMError = { .conversation(.invalidResponse($0)) }
      let cString: UnsafePointer<CChar>? = try LiteRTLMError.get(
        nil, "litert_lm_conversation_render_preface_to_string", renderError
      ) { litert_lm_conversation_render_preface_to_string(handle, $0) }
      guard let cString else {
        throw LiteRTLMError.conversation(
          .invalidResponse(
            LiteRTLMError.nullOutputDetails(
              "litert_lm_conversation_render_preface_to_string", "string")))
      }
      return String(cString: cString)
    }
  }

  /// Gets the number of tokens in the conversation KV Cache (prefill + decode).
  ///
  /// - Throws: A `LiteRTLMError` if the conversation is not alive or the native call fails.
  public func getTokenCount() throws -> Int {
    return try nativeHandle.withHandle { handle in
      let tokenCount = try LiteRTLMError.get(
        0, "litert_lm_conversation_get_token_count",
        { .conversation(.invalidResponse($0)) }
      ) { litert_lm_conversation_get_token_count(handle, $0) }
      return Int(tokenCount)
    }
  }

  /// Retrieves the benchmark information from the conversation.
  ///
  /// - Returns: The benchmark information
  /// - Throws: A `LiteRTLMError` if the benchmark flag is not enabled or info is unavailable.
  public func getBenchmarkInfo() throws -> BenchmarkInfo {
    return try nativeHandle.withHandle { handle in
      if !ExperimentalFlags.enableBenchmark {
        throw LiteRTLMError.conversation(.benchmarkNotEnabled)
      }

      let makeError: (String) -> LiteRTLMError = { details in
        self.logger.error("Failed to read benchmark info: \(details)")
        return LiteRTLMError.conversation(.benchmarkInfoUnavailable)
      }

      let benchmarkInfoPtr = try LiteRTLMError.create(
        "litert_lm_conversation_get_benchmark_info", makeError
      ) { out in
        litert_lm_conversation_get_benchmark_info(handle, out)
      }
      defer { litert_lm_benchmark_info_delete(benchmarkInfoPtr) }

      return try BenchmarkInfo(cBenchmarkInfo: benchmarkInfoPtr, makeError: makeError)
    }
  }

  /// Internal Helper Function to convert a JSON string to a `Message`.
  ///
  /// - Parameter jsonString: The JSON string to convert.
  /// - Returns: The `Message` representation of the JSON string.
  /// - Throws: `LiteRTLMError` if the JSON string is invalid.
  public static func jsonToMessage(_ jsonString: String) throws -> Message {
    guard let data = jsonString.data(using: .utf8),
      let jsonObject = try JSONSerialization.jsonObject(with: data) as? [String: Any]
    else {
      throw LiteRTLMError.message(.failedToConvertToJson)
    }

    var contents: [Content] = []
    if let contentArray = jsonObject["content"] as? [[String: Any]] {
      for item in contentArray {
        if let type = item["type"] as? String {
          switch type {
          case "text":
            if let text = item["text"] as? String {
              contents.append(.text(text))
            }
          case "tool_response":
            if let name = item["name"] as? String, let response = item["response"] {
              let id = item["id"] as? String ?? ""
              contents.append(.toolResponse(name: name, response: response, id: id))
            }
          case "image":
            if let path = item["path"] as? String {
              contents.append(.imageFile(path))
            } else if let blob = item["blob"] as? String, let data = Data(base64Encoded: blob) {
              contents.append(.imageData(data))
            }
          case "audio":
            if let path = item["path"] as? String {
              contents.append(.audioFile(path))
            } else if let blob = item["blob"] as? String, let data = Data(base64Encoded: blob) {
              contents.append(.audioData(data))
            }
          case "video":
            if let frameItems = item["frames"] as? [[String: Any]] {
              var videoFrames: [VideoFrame] = []
              for frameItem in frameItems {
                let timestamp = (frameItem["timestamp"] as? NSNumber)?.doubleValue
                if let timestamp, !timestamp.isFinite || timestamp.sign == .minus {
                  continue
                }
                if let path = frameItem["path"] as? String {
                  videoFrames.append(.imageFile(path, timestamp: timestamp))
                } else if let blob = frameItem["blob"] as? String,
                  let data = Data(base64Encoded: blob)
                {
                  videoFrames.append(.imageData(data, timestamp: timestamp))
                } else if let pixels = frameItem["pixels"] as? String,
                  let data = Data(base64Encoded: pixels),
                  let width = (frameItem["width"] as? NSNumber)?.intValue,
                  let height = (frameItem["height"] as? NSNumber)?.intValue,
                  let expectedBytes = VideoFrame.expectedRgbByteCount(width: width, height: height),
                  data.count == expectedBytes
                {
                  videoFrames.append(
                    .pixels(data, width: width, height: height, timestamp: timestamp))
                }
              }
              let fps = (item["fps"] as? NSNumber)?.doubleValue
              let isValidFps = fps.map { $0.isFinite && $0 > 0 } ?? true
              if !videoFrames.isEmpty && isValidFps {
                contents.append(.videoFrames(videoFrames, fps: fps))
              }
            }
          default: break
          }
        }
      }
    }

    var channels: [String: String] = [:]
    if let channelsDict = jsonObject["channels"] as? [String: Any] {
      for (key, value) in channelsDict {
        if let strValue = value as? String {
          channels[key] = strValue
        }
      }
    }

    var toolCalls: [ToolCall] = []
    if let toolCallsArray = jsonObject["tool_calls"] as? [[String: Any]] {
      toolCalls = Conversation.toolCalls(from: toolCallsArray)
    }

    // A string `finish_reason` marks the message that ends a turn, which may have no content.
    let finishReason = jsonObject["finish_reason"] as? String
    if contents.isEmpty && channels.isEmpty && toolCalls.isEmpty && finishReason == nil {
      throw LiteRTLMError.message(.invalidContent)
    }

    let roleRaw = jsonObject["role"] as? String ?? "user"
    let role: Role
    switch roleRaw {
    case "assistant", "model":
      role = .model
    default:
      role = Role(rawValue: roleRaw) ?? .user
    }

    // Executor stats are only kept on a message that ends a turn.
    var executorStats: ExecutorStats? = nil
    if finishReason != nil, let statsJson = jsonObject["executor_stats"] as? [String: Any] {
      executorStats = ExecutorStats(json: statsJson)
    }
    return Message(
      contents: Contents(contents: contents),
      role: role,
      channels: channels,
      toolCalls: toolCalls,
      finishReason: finishReason,
      executorStats: executorStats
    )
  }

  /// The runtime's `tool_calls` entries as `ToolCall`s; entries without a
  /// function name or arguments are skipped.
  static func toolCalls(from array: [[String: Any]]) -> [ToolCall] {
    array.compactMap { item in
      guard let function = item["function"] as? [String: Any],
        let name = function["name"] as? String,
        let args = function["arguments"] as? [String: Any]
      else { return nil }
      return ToolCall(name: name, id: item["id"] as? String ?? "", arguments: args)
    }
  }

  /// Context object to bridge the C callback to the Swift AsyncThrowingStream.
  class StreamContext {
    fileprivate let nativeHandle: ConversationHandle
    private let turnLock = NSLock()
    private var isTurnActive = false
    var chunkError: Error?
    let continuation: AsyncThrowingStream<Message, Error>.Continuation
    /// The stream's reference to its conversation, dropped by `endStream`.
    var conversation: Conversation?
    var toolCallCount: Int = 0
    var pendingToolCalls: [[String: Any]] = []
    let repetitionPenaltyConfig: RepetitionPenaltyConfig?
    let noRepeatNgramConfig: NoRepeatNgramConfig?
    let suppressTokensConfig: SuppressTokensConfig?
    let maxOutputTokens: Int?
    let responseFormat: ResponseFormat?
    // Reused when sending tool responses, so the whole turn renders with the same context and
    // thinking settings (e.g. enable_thinking) as the original message.
    let extraContext: [String: Any]?
    let thinkingConfig: ThinkingConfig?

    init(
      continuation: AsyncThrowingStream<Message, Error>.Continuation,
      conversation: Conversation,
      repetitionPenaltyConfig: RepetitionPenaltyConfig? = nil,
      noRepeatNgramConfig: NoRepeatNgramConfig? = nil,
      suppressTokensConfig: SuppressTokensConfig? = nil,
      maxOutputTokens: Int? = nil,
      responseFormat: ResponseFormat? = nil,
      extraContext: [String: Any]? = nil,
      thinkingConfig: ThinkingConfig? = nil
    ) {
      self.nativeHandle = conversation.nativeHandle
      self.continuation = continuation
      self.conversation = conversation
      self.repetitionPenaltyConfig = repetitionPenaltyConfig
      self.noRepeatNgramConfig = noRepeatNgramConfig
      self.suppressTokensConfig = suppressTokensConfig
      self.maxOutputTokens = maxOutputTokens
      self.responseFormat = responseFormat
      self.extraContext = extraContext
      self.thinkingConfig = thinkingConfig
    }

    @discardableResult
    func beginTurn() throws -> Bool {
      turnLock.lock()
      let shouldBegin = !isTurnActive
      turnLock.unlock()
      guard shouldBegin else { return false }
      try nativeHandle.beginExclusiveTurn()
      turnLock.lock()
      isTurnActive = true
      turnLock.unlock()
      return true
    }

    func endTurn() {
      turnLock.lock()
      let shouldEnd = isTurnActive
      isTurnActive = false
      turnLock.unlock()
      if shouldEnd {
        nativeHandle.endTurn()
      }
    }

    deinit {
      endTurn()
    }
  }
}

/// Ends the stream from the C callback.
///
/// The callback must not delete the conversation (see "Threading model" in c/engine.h):
/// `litert_lm_conversation_delete` waits for this callback's task, which ends only after the
/// callback returns. So another thread drops the stream's reference to the conversation, and only
/// then wakes the consumer, which deletes the conversation on its own thread if it still holds it.
private func endStream(
  _ context: Conversation.StreamContext, _ userData: UnsafeMutableRawPointer,
  throwing error: Error? = nil
) {
  context.endTurn()
  let conversation = context.conversation.map(Unmanaged.passRetained)
  context.conversation = nil
  let continuation = context.continuation
  DispatchQueue.global().async {
    conversation?.release()
    continuation.finish(throwing: error)
  }
  Unmanaged<Conversation.StreamContext>.fromOpaque(userData).release()
}

/// A callback function to bridge the C callback to the Swift AsyncThrowingStream.
private func streamCallback(
  userData: UnsafeMutableRawPointer?,
  chunk: OpaquePointer?
) {
  guard let userData = userData else { return }

  let context = Unmanaged<Conversation.StreamContext>.fromOpaque(userData).takeUnretainedValue()

  var isFinal = false
  defer {
    if isFinal { context.nativeHandle.endStream() }
  }
  let errorMessage: UnsafePointer<CChar>?
  let responseJson: UnsafePointer<CChar>?
  var finishReason: UnsafePointer<CChar>? = nil
  var executorStatsJson: UnsafePointer<CChar>? = nil
  do {
    let makeError: (String) -> LiteRTLMError = { .conversation(.invalidResponse($0)) }
    isFinal = try LiteRTLMError.get(false, "litert_lm_stream_chunk_is_final", makeError) {
      litert_lm_stream_chunk_is_final(chunk, $0)
    }
    if let error = context.chunkError {
      if isFinal { endStream(context, userData, throwing: error) }
      return
    }
    // A chunk without an error or text yields a nil result.
    errorMessage = try LiteRTLMError.get(nil, "litert_lm_stream_chunk_get_error", makeError) {
      litert_lm_stream_chunk_get_error(chunk, $0)
    }
    responseJson = try LiteRTLMError.get(nil, "litert_lm_stream_chunk_get_text", makeError) {
      litert_lm_stream_chunk_get_text(chunk, $0)
    }
    // Only the final chunk of a turn that ended says how it ended.
    if isFinal {
      finishReason = try LiteRTLMError.get(
        nil, "litert_lm_stream_chunk_get_finish_reason", makeError
      ) { litert_lm_stream_chunk_get_finish_reason(chunk, $0) }
      executorStatsJson = try LiteRTLMError.get(
        nil, "litert_lm_stream_chunk_get_executor_stats_json", makeError
      ) { litert_lm_stream_chunk_get_executor_stats_json(chunk, $0) }
    }
  } catch {
    if isFinal {
      endStream(context, userData, throwing: error)
    } else {
      context.chunkError = error
      context.continuation.finish(throwing: error)
    }
    return
  }

  if let errorMessage = errorMessage {
    let error = conversationStreamError(
      LiteRTLMError.statusCode(ofChunk: chunk), String(cString: errorMessage))
    endStream(context, userData, throwing: error)
    return
  }

  if let responseJson = responseJson {
    let responseString = String(cString: responseJson)
    do {
      guard let responseData = responseString.data(using: .utf8),
        let jsonObject = try JSONSerialization.jsonObject(with: responseData) as? [String: Any]
      else {
        throw LiteRTLMError.conversation(.invalidJson("Invalid JSON chunk"))
      }

      var shouldYield = jsonObject["content"] != nil || jsonObject["channels"] != nil
      if let toolCalls = jsonObject["tool_calls"] as? [[String: Any]], !toolCalls.isEmpty {
        if context.conversation?.automaticToolCalling == false {
          shouldYield = true
        } else {
          context.pendingToolCalls.append(contentsOf: toolCalls)
        }
      }
      if shouldYield {
        let message = try Conversation.jsonToMessage(responseString)
        context.continuation.yield(message)
      }
    } catch {
      logger.error("Failed to parse response JSON: \(error.localizedDescription)")
      // The native producer still owns this context until its terminal callback.
      context.chunkError = error
      context.continuation.finish(throwing: error)
      return
    }
  }

  if isFinal {
    if !context.pendingToolCalls.isEmpty {
      if context.toolCallCount >= recurringToolCallLimit {
        let error = context.nativeHandle.wasCancelled
          ? LiteRTLMError.conversation(.cancelled)
          : LiteRTLMError.conversation(
            .recurringToolCallLimitExceeded(limit: recurringToolCallLimit))
        endStream(context, userData, throwing: error)
        return
      }

      context.toolCallCount += 1
      let toolCalls = context.pendingToolCalls
      context.pendingToolCalls = []

      Task {
        do {
          guard let conversation = context.conversation else {
            throw LiteRTLMError.conversation(.notAlive)
          }
          let toolResponseJson = try await conversation.handleToolCalls(toolCalls)
          // The tool choice applies to the first message only, to avoid endless recursive tool
          // calls. For finer control, disable automatic tool calling.
          try conversation.sendToStream(
            messageJson: toolResponseJson,
            extraContext: context.extraContext,
            repetitionPenaltyConfig: context.repetitionPenaltyConfig,
            noRepeatNgramConfig: context.noRepeatNgramConfig,
            suppressTokensConfig: context.suppressTokensConfig,
            maxOutputTokens: context.maxOutputTokens,
            thinkingConfig: context.thinkingConfig,
            responseFormat: context.responseFormat,
            context: context
          )
        } catch {
          if error as? LiteRTLMError == .conversation(.notAlive),
            context.nativeHandle.wasCancelled
          {
            endStream(context, userData, throwing: LiteRTLMError.conversation(.cancelled))
          } else {
            endStream(context, userData, throwing: error)
          }
          return
        }
        // Release the reference for the current (finished) call.
        // The new call from sendToStream created its own retained reference.
        Unmanaged<Conversation.StreamContext>.fromOpaque(userData).release()
      }
    } else {
      // Only the last round ends the turn, so the earlier rounds' end is swallowed. Malformed
      // stats don't fail the turn that already ended.
      context.endTurn()
      if let finishReason = finishReason {
        var executorStats: ExecutorStats? = nil
        if let executorStatsJson = executorStatsJson {
          do {
            executorStats = try ExecutorStats(jsonString: String(cString: executorStatsJson))
          } catch {
            logger.error("Failed to parse executor stats JSON: \(error.localizedDescription)")
          }
        }
        context.continuation.yield(
          Message(finishReason: String(cString: finishReason), executorStats: executorStats))
      }
      endStream(context, userData)
    }
  }
}

/// Returns the error of a blocking `send_message` call that failed with the details `details`:
/// `.conversation(.cancelled)` for a cancelled turn, i.e. if their status code is `.cancelled`.
func conversationSendError(_ details: String) -> LiteRTLMError {
  if LiteRTLMError.statusCode(ofDetails: details) == .cancelled {
    return .conversation(.cancelled)
  }
  return .conversation(.invalidResponse(details))
}

/// Returns the error of a conversation stream whose chunk carries the status code `code` and the
/// native error message `message`: `.conversation(.cancelled)` for a cancelled turn.
func conversationStreamError(_ code: LiteRTLMStatusCode, _ message: String) -> LiteRTLMError {
  if code == .cancelled {
    return .conversation(.cancelled)
  }
  return .conversation(
    .invalidResponse(
      LiteRTLMError.failureDetails("litert_lm_conversation_send_message_stream", code, message)))
}
