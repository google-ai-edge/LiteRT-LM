// Copyright 2026 The ODML Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import XCTest
import CLiteRTLM

@testable import LiteRTLM

/// Returns the full path to a test data resource.
func testDataPath(forResource resource: String) -> String {
  guard let testSrcdir = ProcessInfo.processInfo.environment["TEST_SRCDIR"] else {
    fatalError("TEST_SRCDIR not set.")
  }
  return "\(testSrcdir)/\(resource)"
}

/// A tool that makes a conversation parse tool calls. The tests do not expect it to run.
private struct NeverCalledTool: Tool {
  static let name = "neverCalled"
  static let description = "A tool that the tests do not expect to run."
  func run() async throws -> Any {
    return ()
  }
}

class ConversationTests: XCTestCase {

  var engine: Engine!
  var testModelPath: String!
  var testMultiPrefillModelPath: String!

  override func setUp() async throws {
    try await super.setUp()
    // swift-format-ignore
    let modelResource =
      "runtime/testdata/test_lm.litertlm"
    let modelPath = testDataPath(forResource: modelResource)
    self.testModelPath = modelPath
    self.testMultiPrefillModelPath = URL(fileURLWithPath: modelPath)
      .deletingLastPathComponent()
      .appendingPathComponent("test_lm_multi_prefill.litertlm")
      .path
    ExperimentalFlags.optIntoExperimentalAPIs()
    ExperimentalFlags.enableBenchmark = true
    ExperimentalFlags.visualTokenBudget = 10
    let engineConfig = try EngineConfig(
      modelPath: modelPath, maxNumTokens: 10, cacheDir: NSTemporaryDirectory())
    engine = Engine(engineConfig: engineConfig)
    try await engine.initialize()
  }

  func testCreateConversationWithSystemMessageWithoutSamplerConfig() async throws {
    let config = ConversationConfig(
      systemMessage: Message("You are a helpful assistant."))

    let conversation = try await self.engine.createConversation(with: config)
    XCTAssertTrue(conversation.isAlive)
  }

  func testConversationConfigChatTemplate() {
    let defaultConfig = ConversationConfig()
    XCTAssertNil(defaultConfig.chatTemplate)

    let customConfig = ConversationConfig(chatTemplate: "custom_template")
    XCTAssertEqual(customConfig.chatTemplate, "custom_template")
  }

  func testConversationConfigSpeculativeDecodingConfig() {
    let defaultConfig = ConversationConfig()
    XCTAssertNil(defaultConfig.speculativeDecodingConfig)

    for mode in [SpeculativeDecodingMode.off, .on, .adaptive] {
      let config = ConversationConfig(
        speculativeDecodingConfig: SpeculativeDecodingConfig(mode: mode))
      XCTAssertEqual(config.speculativeDecodingConfig?.mode, mode)
    }
  }

  func testSpeculativeDecodingConfigDefaults() {
    XCTAssertNil(SpeculativeDecodingConfig().mode)
    XCTAssertNil(SpeculativeDecodingConfig().lenience)
  }

  func testSpeculativeDecodingConfigLenience() {
    let config = SpeculativeDecodingConfig(mode: .on, lenience: 0.25)
    XCTAssertEqual(config.mode, .on)
    XCTAssertEqual(config.lenience, 0.25)
  }

  func testCreateConversationWithSpeculativeLenience() async throws {
    let config = ConversationConfig(
      speculativeDecodingConfig: SpeculativeDecodingConfig(lenience: 0.5))
    let conversation = try await self.engine.createConversation(with: config)
    XCTAssertTrue(conversation.isAlive)
  }

  func testCreateConversationRejectsInvalidSpeculativeLenience() async throws {
    let config = ConversationConfig(
      speculativeDecodingConfig: SpeculativeDecodingConfig(lenience: 1.5))
    do {
      _ = try await self.engine.createConversation(with: config)
      XCTFail("Expected an error for lenience outside [0, 1].")
    } catch LiteRTLMError.engine(.failedToCreateSessionConfig) {
      // Expected.
    }
  }

  func testEngineConfigSpeculativeDecodingConfig() throws {
    XCTAssertNil(try EngineConfig(modelPath: "model.litertlm").speculativeDecodingConfig)
    let config = try EngineConfig(
      modelPath: "model.litertlm",
      speculativeDecodingConfig: SpeculativeDecodingConfig(mode: .adaptive))
    XCTAssertEqual(config.speculativeDecodingConfig?.mode, .adaptive)
  }

  // Marked deprecated so that exercising the deprecated `enableSpeculativeDecoding` API does not
  // emit deprecation warnings.
  @available(*, deprecated)
  func testConversationConfigDeprecatedEnableSpeculativeDecoding() {
    let enabledConfig = ConversationConfig(enableSpeculativeDecoding: true)
    XCTAssertEqual(enabledConfig.speculativeDecodingConfig?.mode, .on)
    XCTAssertEqual(enabledConfig.enableSpeculativeDecoding, true)

    let disabledConfig = ConversationConfig(enableSpeculativeDecoding: false)
    XCTAssertEqual(disabledConfig.speculativeDecodingConfig?.mode, .off)
    XCTAssertEqual(disabledConfig.enableSpeculativeDecoding, false)

    let unsetConfig = ConversationConfig(enableSpeculativeDecoding: nil)
    XCTAssertNil(unsetConfig.speculativeDecodingConfig)
    XCTAssertNil(unsetConfig.enableSpeculativeDecoding)

    // A mode set in `speculativeDecodingConfig` takes precedence.
    let overriddenConfig = ConversationConfig(
      enableSpeculativeDecoding: false,
      speculativeDecodingConfig: SpeculativeDecodingConfig(mode: .adaptive))
    XCTAssertEqual(overriddenConfig.speculativeDecodingConfig?.mode, .adaptive)
    XCTAssertEqual(overriddenConfig.enableSpeculativeDecoding, false)

    // Without a mode in `speculativeDecodingConfig`, the deprecated flag sets it.
    let mergedConfig = ConversationConfig(
      enableSpeculativeDecoding: true, speculativeDecodingConfig: SpeculativeDecodingConfig())
    XCTAssertEqual(mergedConfig.speculativeDecodingConfig?.mode, .on)

    // The non-deprecated initializer does not set the deprecated property.
    let newApiConfig = ConversationConfig(
      speculativeDecodingConfig: SpeculativeDecodingConfig(mode: .on))
    XCTAssertNil(newApiConfig.enableSpeculativeDecoding)
  }

  func testSpeculativeDecodingModeCValue() {
    XCTAssertEqual(SpeculativeDecodingMode.off.cValue, kLiteRtLmSpeculativeDecodingModeOff)
    XCTAssertEqual(SpeculativeDecodingMode.on.cValue, kLiteRtLmSpeculativeDecodingModeOn)
    XCTAssertEqual(
      SpeculativeDecodingMode.adaptive.cValue, kLiteRtLmSpeculativeDecodingModeAdaptive)
  }

  func testCreateConversationWithSpeculativeDecodingOff() async throws {
    let config = ConversationConfig(
      speculativeDecodingConfig: SpeculativeDecodingConfig(mode: .off))

    let conversation = try await self.engine.createConversation(with: config)
    XCTAssertTrue(conversation.isAlive)
  }

  func testConversationConfigSystemMessageSerialization() throws {
    let config = ConversationConfig(
      systemMessage: Message("Talk like a pirate", role: .system))

    guard let systemMessage = config.systemMessage else {
      XCTFail("systemMessage should not be nil")
      return
    }

    let contentsJsonStr = try systemMessage.contents.jsonString

    // Validate it results in the expected "flat" content JSON
    guard let data = contentsJsonStr.data(using: String.Encoding.utf8),
      let arr = try JSONSerialization.jsonObject(with: data) as? [[String: Any]]
    else {
      XCTFail("Should be a flat JSON array")
      return
    }

    XCTAssertEqual(arr.count, 1)
    XCTAssertEqual(arr[0]["type"] as? String, "text")
    XCTAssertEqual(arr[0]["text"] as? String, "Talk like a pirate")
    XCTAssertNil(arr[0]["role"])
  }

  func testCreateConversationWithoutSystemMessageAndSamplerConfig() async throws {
    let conversation = try await self.engine.createConversation()
    XCTAssertTrue(conversation.isAlive)
  }

  func testCreateConversationWithSamplerConfigAndSystemMessage() async throws {
    let config = ConversationConfig(
      systemMessage: Message("You are a helpful assistant."),
      samplerConfig: try SamplerConfig(topK: 10, topP: 0.5, temperature: 0.5, seed: 123))
    let conversation = try await self.engine.createConversation(with: config)
    XCTAssertTrue(conversation.isAlive)
  }

  func testCreateConversationWithSamplerConfigWithoutSystemMessage() async throws {
    let config = ConversationConfig(
      samplerConfig: try SamplerConfig(topK: 10, topP: 0.5, temperature: 0.5, seed: 123))
    let conversation = try await self.engine.createConversation(with: config)
    XCTAssertTrue(conversation.isAlive)
  }

  func testSendMessageReturnsMessage() async throws {
    let conversation = try await self.engine.createConversation(with: ConversationConfig())
    XCTAssertTrue(conversation.isAlive)

    let response = try await conversation.sendMessage(Message("Hello"))
    XCTAssertEqual(response.contents.count, 1)
    switch response.contents[0] {
    case .text(let text):
      XCTAssertFalse(text.isEmpty)
    default:
      XCTFail("Response should be text but received \(response.contents[0])")
    }
    // The response ends the turn.
    XCTAssertNotNil(response.finishReason)
  }

  func testSendMessageStream() async throws {
    let conversation = try await self.engine.createConversation(with: ConversationConfig())
    XCTAssertTrue(conversation.isAlive)

    let message = Message("How are you")
    var chunks: [Message] = []

    for try await chunk in conversation.sendMessageStream(message) {
      chunks.append(chunk)
    }
    XCTAssertEqual(chunks.count, 7)
    XCTAssertEqual(chunks.map(\.toString).joined(), "stöstöstöstöstö mengenal")
    // Only the last element, which has no content, ends the turn.
    XCTAssertTrue(chunks.dropLast().allSatisfy { $0.finishReason == nil })
    let endOfTurn = try XCTUnwrap(chunks.last)
    XCTAssertTrue(endOfTurn.contents.isEmpty)
    XCTAssertEqual(endOfTurn.role, .model)
    XCTAssertNotNil(endOfTurn.finishReason)
  }

  func testSendMessageStreamAndCancel() async throws {
    let conversation = try await self.engine.createConversation(with: ConversationConfig())
    XCTAssertTrue(conversation.isAlive)

    let message = Message("Hello")
    var accumulatedText = ""
    var chunkCount = 0
    var didReceiveError: Error?

    let stream = conversation.sendMessageStream(message)

    try conversation.cancel()

    do {
      for try await chunk in stream {
        chunkCount += 1
        accumulatedText += chunk.toString
      }
      XCTFail("Stream should have thrown an error.")
    } catch {
      didReceiveError = error
    }

    XCTAssertNotNil(didReceiveError, "Stream should throw an error when cancelled.")
    let error = didReceiveError as? LiteRTLMError
    XCTAssertEqual(error, .conversation(.cancelled))
    XCTAssertEqual(error?.statusCode, .cancelled)
  }

  func testStreamErrorDetectsCancellationByStatusCode() {
    XCTAssertEqual(conversationStreamError(.cancelled, "Task cancelled"), .conversation(.cancelled))
    let error = conversationStreamError(.internal, "CANCELLED: not a cancellation")
    guard case .conversation(.invalidResponse(let details)) = error else {
      return XCTFail("Unexpected error: \(error)")
    }
    XCTAssertEqual(error.statusCode, .internal)
    XCTAssertTrue(details.hasSuffix("CANCELLED: not a cancellation"), details)

    let cancelled = LiteRTLMError.conversation(.cancelled)
    XCTAssertEqual(cancelled.statusCode, .cancelled)
    XCTAssertFalse(cancelled.errorDescription?.isEmpty ?? true)
    XCTAssertNotEqual(cancelled, .conversation(.invalidResponse("CANCELLED: Task cancelled")))
  }

  func testSendErrorDetectsCancellationByStatusCode() {
    let cancelled = LiteRTLMError.failureDetails(
      "litert_lm_conversation_send_message", .cancelled, "Task cancelled")
    XCTAssertEqual(conversationSendError(cancelled), .conversation(.cancelled))
    for code in [LiteRTLMStatusCode.internal, .invalidArgument, .failedPrecondition] {
      let details = LiteRTLMError.failureDetails(
        "litert_lm_conversation_send_message", code, "CANCELLED: not a cancellation")
      let error = conversationSendError(details)
      XCTAssertEqual(error, .conversation(.invalidResponse(details)))
      XCTAssertEqual(error.statusCode, code)
    }
    // Details without a native status aren't a cancellation either.
    XCTAssertEqual(
      conversationSendError("CANCELLED: Task cancelled"),
      .conversation(.invalidResponse("CANCELLED: Task cancelled")))
  }

  func testFailedStreamHasNoEndOfTurn() async throws {
    let conversation = try await self.engine.createConversation(with: ConversationConfig())
    let stream = conversation.sendMessageStream(Message("Hello"))
    try conversation.cancel()

    do {
      for try await chunk in stream {
        XCTAssertNil(chunk.finishReason)
      }
      XCTFail("Stream should have thrown an error.")
    } catch {}
  }

  func testStreamEndsOnceWhenToolCallFailsToParse() async throws {
    // swift-format-ignore
    let modelResource =
      "runtime/testdata/fake_gemma4.litertlm"
    let localEngine = Engine(
      engineConfig: try EngineConfig(
        modelPath: testDataPath(forResource: modelResource),
        maxNumTokens: 256,
        cacheDir: NSTemporaryDirectory()
      )
    )
    try await localEngine.initialize()
    var conversation: Conversation? = try await localEngine.createConversation(
      with: ConversationConfig(
        tools: [NeverCalledTool()], automaticToolCalling: false, enableResponseFormat: true))

    // This response format makes the model write a tool call that does not parse. A response format
    // applies only without automatic tool calling.
    let stream = conversation!.sendMessageStream(
      Message("Hello"),
      responseFormat: ResponseFormat.regex(pattern: "<\\|tool_call>call:x\\{<tool_call\\|>"))
    do {
      for try await _ in stream {}
      XCTFail("Stream should have thrown an error.")
    } catch LiteRTLMError.conversation(.invalidResponse(let details)) {
      XCTAssertTrue(details.contains("Failed to parse tool calls"), details)
      // The stream's native failure reports the code of its native status.
      let statusCode = LiteRTLMError.conversation(.invalidResponse(details)).statusCode
      XCTAssertNotNil(statusCode, details)
      XCTAssertNotEqual(statusCode, .ok)
    }

    // Deleting the conversation waits for its task, so whatever the runtime sends after the error
    // has arrived by now. A chunk after the error would find the stream's state gone.
    conversation = nil
  }

  func testBenchmarkInfoOnEmptyConversation() async throws {
    let conversation = try await self.engine.createConversation(with: ConversationConfig())
    XCTAssertTrue(conversation.isAlive)

    // No messages are sent in the conversation, so all the benchmark values should be 0.
    let benchmarkInfo = try conversation.getBenchmarkInfo()
    XCTAssertEqual(benchmarkInfo.lastPrefillTokenCount, 0)
    XCTAssertEqual(benchmarkInfo.lastDecodeTokenCount, 0)
  }

  func testBenchmarkInfoOnNonEmptyConversation() async throws {
    let conversation = try await self.engine.createConversation(with: ConversationConfig())
    XCTAssertTrue(conversation.isAlive)
    let _ = try await conversation.sendMessage(Message("Hello World"))
    let benchmarkInfo = try conversation.getBenchmarkInfo()
    XCTAssertGreaterThan(benchmarkInfo.lastPrefillTokenCount, 0)
    XCTAssertGreaterThan(benchmarkInfo.lastDecodeTokenCount, 0)
  }

  func testConversationGetTokenCountSucceeds() async throws {
    let conversation = try await self.engine.createConversation(with: ConversationConfig())
    XCTAssertTrue(conversation.isAlive)
    XCTAssertEqual(try conversation.getTokenCount(), 0)

    let _ = try await conversation.sendMessage(Message("How are you"))
    XCTAssertEqual(try conversation.getTokenCount(), 10)
  }

  func testSendMessageWithExtraContextReturnsMessage() async throws {
    let conversation = try await self.engine.createConversation(with: ConversationConfig())
    XCTAssertTrue(conversation.isAlive)

    let extraContext: [String: Any] = ["key": "value"]
    let response = try await conversation.sendMessage(
      Message("How are you"), extraContext: extraContext)

    XCTAssertEqual(response.contents.count, 1)
    switch response.contents[0] {
    case .text(let text):
      XCTAssertFalse(text.isEmpty)
    default:
      XCTFail("Response should be text but received \(response.contents[0])")
    }
  }

  func testSendMessageStreamWithExtraContext() async throws {
    let conversation = try await self.engine.createConversation(with: ConversationConfig())
    XCTAssertTrue(conversation.isAlive)

    let message = Message("How are you")
    let extraContext: [String: Any] = ["key": "value"]
    var accumulatedText = ""
    var chunkCount = 0

    for try await chunk in conversation.sendMessageStream(message, extraContext: extraContext) {
      chunkCount += 1
      accumulatedText += chunk.toString
    }

    XCTAssertGreaterThan(chunkCount, 0)
    XCTAssertFalse(accumulatedText.isEmpty)
  }

  func testCreateConversationWithInitialMessages() async throws {
    let config = ConversationConfig(
      initialMessages: [
        Message("Hello", role: .user),
        Message("Hi there!", role: .model),
      ]
    )

    let conversation = try await self.engine.createConversation(with: config)
    XCTAssertTrue(conversation.isAlive)

    let response = try await conversation.sendMessage(Message("How are you?"))
    XCTAssertFalse(response.contents.isEmpty)
  }

  func testCreateConversationWithBothSystemMessageAndInitialSystemMessageFails() async throws {
    let config = ConversationConfig(
      systemMessage: Message("You are a helpful assistant."),
      initialMessages: [
        Message("Hello", role: .system),
        Message("Hi there!", role: .model),
      ]
    )

    do {
      let _ = try await self.engine.createConversation(with: config)
      XCTFail("Should have thrown error for multiple system messages")
    } catch let error as LiteRTLMError {
      XCTAssertEqual(error, LiteRTLMError.config(.multipleSystemMessages))
    } catch {
      XCTFail("Unexpected error: \(error)")
    }
  }

  func testCreateConversationWithMultipleInitialSystemMessagesFails() async throws {
    let config = ConversationConfig(
      initialMessages: [
        Message("Hello", role: .system),
        Message("Hi there!", role: .system),
      ]
    )

    do {
      let _ = try await self.engine.createConversation(with: config)
      XCTFail("Should have thrown error for multiple system messages")
    } catch let error as LiteRTLMError {
      XCTAssertEqual(error, LiteRTLMError.config(.multipleSystemMessages))
    } catch {
      XCTFail("Unexpected error: \(error)")
    }
  }

  func testCreateConversationWithSingleInitialSystemMessageSucceeds() async throws {
    let config = ConversationConfig(
      initialMessages: [
        Message("You are a helpful assistant.", role: .system),
        Message("Hello", role: .user),
      ]
    )

    let conversation = try await self.engine.createConversation(with: config)
    XCTAssertTrue(conversation.isAlive)
  }

  func testRenderMessageIntoString() async throws {
    let conversation = try await self.engine.createConversation(with: ConversationConfig())
    XCTAssertTrue(conversation.isAlive)

    let rendered = try conversation.renderMessageIntoString(Message("Hello world", role: .user))
    XCTAssertFalse(rendered.isEmpty)
    XCTAssertTrue(rendered.contains("Hello world"))
  }

  func testCreateConversationWithChatTemplate() async throws {
    let template = """
      {%- for message in messages -%}
        {{- '<start_of_turn>' + message.role + '\n' -}}
        {{- message.content[0].text + '<end_of_turn>\n' -}}
      {%- endfor -%}
      """
    let config = ConversationConfig(chatTemplate: template)
    let conversation = try await self.engine.createConversation(with: config)
    XCTAssertTrue(conversation.isAlive)

    let rendered = try conversation.renderMessageIntoString(Message("How are you", role: .user))
    XCTAssertEqual(rendered, "<start_of_turn>user\nHow are you<end_of_turn>\n")
  }

  func testRenderPrefaceIntoString() async throws {
    let config = ConversationConfig(
      initialMessages: [Message("You are a helpful assistant", role: .system)]
    )
    let conversation = try await self.engine.createConversation(with: config)
    XCTAssertTrue(conversation.isAlive)

    let rendered = try conversation.renderPrefaceIntoString()
    XCTAssertFalse(rendered.isEmpty)
    XCTAssertTrue(rendered.contains("You are a helpful assistant"))
  }

  func testCreateConversationWithBothKindsOfTools() async throws {
    let template = """
      {%- for tool in tools -%}{{- tool | tojson -}}{%- endfor -%}
      {%- for message in messages -%}{{- message.content[0].text -}}{%- endfor -%}
      """
    let config = ConversationConfig(
      systemMessage: Message("You are a helpful assistant."),
      tools: [WeatherOpenApiTool(), TimeTool()], chatTemplate: template)
    let conversation = try await self.engine.createConversation(with: config)

    let rendered = try conversation.renderPrefaceIntoString()
    // The OpenApiTool comes first, so the first of each key is in its description, whose keys
    // keep the order they are written in.
    let keys = ["\"type\"", "\"function\"", "\"name\"", "\"description\"", "\"parameters\""]
    let positions = try keys.map { try XCTUnwrap(rendered.range(of: $0), "\($0) in \(rendered)") }
    XCTAssertEqual(
      positions.map(\.lowerBound), positions.map(\.lowerBound).sorted(), "key order: \(rendered)")
    let weather = try XCTUnwrap(rendered.range(of: "get_weather"), rendered)
    let time = try XCTUnwrap(rendered.range(of: "get_time"), rendered)
    XCTAssertLessThan(weather.lowerBound, time.lowerBound, "list order: \(rendered)")
    XCTAssertTrue(rendered.contains("You are a helpful assistant."))
  }

  func testSendMessageWithRepetitionPenalty() async throws {
    let conversation = try await self.engine.createConversation(with: ConversationConfig())
    XCTAssertTrue(conversation.isAlive)

    let response = try await conversation.sendMessage(
      Message("Hello"),
      repetitionPenaltyConfig: RepetitionPenaltyConfig(
        repetitionPenalty: 2.0, presencePenalty: 0.6, frequencyPenalty: 0.6, windowSize: 10)
    )
    XCTAssertFalse(response.contents.isEmpty)
  }

  func testSendStreamMessageWithRepetitionPenalty() async throws {
    let conversation = try await self.engine.createConversation(with: ConversationConfig())
    XCTAssertTrue(conversation.isAlive)

    let message = Message("Hello")
    var chunkCount = 0

    for try await _ in conversation.sendMessageStream(
      message,
      repetitionPenaltyConfig: RepetitionPenaltyConfig(
        repetitionPenalty: 2.0, presencePenalty: 0.6, frequencyPenalty: 0.6, windowSize: 10)
    ) {
      chunkCount += 1
    }
    XCTAssertGreaterThan(chunkCount, 0)
  }

  func testSendMessageWithNoRepeatNgram() async throws {
    let conversation = try await self.engine.createConversation(with: ConversationConfig())
    XCTAssertTrue(conversation.isAlive)

    let response = try await conversation.sendMessage(
      Message("Hello"),
      noRepeatNgramConfig: NoRepeatNgramConfig(noRepeatNgramSize: 5, windowSize: 10)
    )
    XCTAssertFalse(response.contents.isEmpty)
  }

  func testSendStreamMessageWithNoRepeatNgram() async throws {
    let conversation = try await self.engine.createConversation(with: ConversationConfig())
    XCTAssertTrue(conversation.isAlive)

    let message = Message("Hello")
    var chunkCount = 0

    for try await _ in conversation.sendMessageStream(
      message,
      noRepeatNgramConfig: NoRepeatNgramConfig(noRepeatNgramSize: 5, windowSize: 10)
    ) {
      chunkCount += 1
    }
    XCTAssertGreaterThan(chunkCount, 0)
  }

  func testSendMessageWithSuppressTokens() async throws {
    let conversation = try await self.engine.createConversation(with: ConversationConfig())
    XCTAssertTrue(conversation.isAlive)

    let response = try await conversation.sendMessage(
      Message("Hello"),
      suppressTokensConfig: SuppressTokensConfig(suppressTokens: [1, 2, 3])
    )
    XCTAssertFalse(response.contents.isEmpty)
  }

  func testSendStreamMessageWithSuppressTokens() async throws {
    let conversation = try await self.engine.createConversation(with: ConversationConfig())
    XCTAssertTrue(conversation.isAlive)

    let message = Message("Hello")
    var chunkCount = 0

    for try await _ in conversation.sendMessageStream(
      message,
      suppressTokensConfig: SuppressTokensConfig(suppressTokens: [1, 2, 3])
    ) {
      chunkCount += 1
    }
    XCTAssertGreaterThan(chunkCount, 0)
  }

  func testCreateConversationWithThinkingConfig() async throws {
    let config = ConversationConfig(
      thinkingConfig: ThinkingConfig(enableThinking: true, thinkingTokenBudget: 32)
    )
    let conversation = try await self.engine.createConversation(with: config)
    XCTAssertTrue(conversation.isAlive)
  }

  func testSendMessageWithThinkingConfig() async throws {
    let conversation = try await self.engine.createConversation(with: ConversationConfig())
    XCTAssertTrue(conversation.isAlive)

    let response = try await conversation.sendMessage(
      Message("Hello"),
      thinkingConfig: ThinkingConfig(enableThinking: true, thinkingTokenBudget: 32)
    )
    XCTAssertFalse(response.contents.isEmpty)
  }

  func testSendMessageStreamWithThinkingConfig() async throws {
    let conversation = try await self.engine.createConversation(with: ConversationConfig())
    XCTAssertTrue(conversation.isAlive)

    let message = Message("Hello")
    var chunkCount = 0

    for try await _ in conversation.sendMessageStream(
      message,
      thinkingConfig: ThinkingConfig(enableThinking: true, thinkingTokenBudget: 32)
    ) {
      chunkCount += 1
    }
    XCTAssertGreaterThan(chunkCount, 0)
  }

  func testResponseFormatCreation() throws {
    let schemaStr = "{\"type\": \"object\"}"
    let formatFromString = try ResponseFormat.json(schema: schemaStr)
    XCTAssertEqual(formatFromString.type, .jsonObject)
    XCTAssertEqual(formatFromString.schemaOrPattern, schemaStr)

    let schemaMap: [String: Any] = ["type": "object"]
    let formatFromMap = try ResponseFormat.json(schema: schemaMap)
    XCTAssertEqual(formatFromMap.type, .jsonObject)
    XCTAssertTrue(formatFromMap.schemaOrPattern.contains("type"))

    let regexPattern = "[0-9]{3}"
    let formatRegex = ResponseFormat.regex(pattern: regexPattern)
    XCTAssertEqual(formatRegex.type, .regex)
    XCTAssertEqual(formatRegex.schemaOrPattern, regexPattern)
  }

  func testResponseFormatInvalidJsonSchemaThrows() throws {
    let invalidSchema = "{invalid_json: true"
    do {
      _ = try ResponseFormat.json(schema: invalidSchema)
      XCTFail("Expected invalidJsonSchema error to be thrown")
    } catch let error as LiteRTLMError {
      XCTAssertEqual(error, LiteRTLMError.config(.invalidJsonSchema(invalidSchema)))
    }
  }

  func testSendMessageWithoutEnableResponseFormatThrows() async throws {
    let conversation = try await self.engine.createConversation(with: ConversationConfig())
    XCTAssertTrue(conversation.isAlive)

    do {
      _ = try await conversation.sendMessage(
        Message("Hello"),
        responseFormat: ResponseFormat.regex(pattern: "[0-9]{3}")
      )
      XCTFail("Expected responseFormatNotEnabled error to be thrown")
    } catch let error as LiteRTLMError {
      XCTAssertEqual(error, LiteRTLMError.conversation(.responseFormatNotEnabled))
    }
  }

  func testSendMessageStreamWithoutEnableResponseFormatThrows() async throws {
    let conversation = try await self.engine.createConversation(with: ConversationConfig())
    XCTAssertTrue(conversation.isAlive)

    let message = Message("Hello")
    let stream = conversation.sendMessageStream(
      message,
      responseFormat: ResponseFormat.regex(pattern: "[0-9]{3}")
    )

    do {
      for try await _ in stream {
        XCTFail("Expected responseFormatNotEnabled error, but got a chunk")
      }
      XCTFail("Expected responseFormatNotEnabled error to be thrown")
    } catch let error as LiteRTLMError {
      XCTAssertEqual(error, LiteRTLMError.conversation(.responseFormatNotEnabled))
    }
  }

  func testSendMessageWithResponseFormatRegex() async throws {
    let config = ConversationConfig(enableResponseFormat: true)
    let conversation = try await self.engine.createConversation(with: config)
    XCTAssertTrue(conversation.isAlive)

    let response = try await conversation.sendMessage(
      Message("What is 1+1?"),
      responseFormat: ResponseFormat.regex(pattern: "aiedge")
    )
    XCTAssertFalse(response.contents.isEmpty)
  }

  private static let allToolChoices: [ToolChoice] = [
    .auto(),
    .none(),
    .required(),
    .forcedFunction(name: "get_weather"),
    .allowedTools(names: ["get_weather"]),
    .allowedTools(names: ["get_weather"], required: true),
  ]

  private func functionReferenceJson(_ name: String) -> [String: Any] {
    return ["type": "function", "function": ["name": name]]
  }

  private func parseJsonObject(
    _ jsonString: String, file: StaticString = #filePath, line: UInt = #line
  ) throws -> NSDictionary {
    let data = try XCTUnwrap(jsonString.data(using: .utf8), file: file, line: line)
    return try XCTUnwrap(
      JSONSerialization.jsonObject(with: data) as? NSDictionary, file: file, line: line)
  }

  func testToolChoiceJsonString() throws {
    XCTAssertEqual(try ToolChoice.auto().jsonString(), "\"auto\"")
    XCTAssertEqual(try ToolChoice.none().jsonString(), "\"none\"")
    XCTAssertEqual(try ToolChoice.required().jsonString(), "\"required\"")
    XCTAssertEqual(
      try parseJsonObject(ToolChoice.forcedFunction(name: "get_weather").jsonString()),
      functionReferenceJson("get_weather") as NSDictionary)

    let allowedTools: [String: Any] = [
      "mode": "auto",
      "tools": [functionReferenceJson("get_weather"), functionReferenceJson("get_time")],
    ]
    XCTAssertEqual(
      try parseJsonObject(
        ToolChoice.allowedTools(names: ["get_weather", "get_time"]).jsonString()),
      ["type": "allowed_tools", "allowed_tools": allowedTools] as NSDictionary)

    let requiredAllowedTools: [String: Any] = [
      "mode": "required",
      "tools": [functionReferenceJson("get_weather")],
    ]
    XCTAssertEqual(
      try parseJsonObject(
        ToolChoice.allowedTools(names: ["get_weather"], required: true).jsonString()),
      ["type": "allowed_tools", "allowed_tools": requiredAllowedTools] as NSDictionary)
  }

  func testToolChoiceNoneIsNotOptionalNone() {
    // `.none()` can't be `Optional.none`, which isn't callable.
    let toolChoice: ToolChoice? = .none()
    XCTAssertEqual(toolChoice, ToolChoice.none())
  }

  func testSendMessageWithToolChoice() async throws {
    // Without tools, the tool choice is not used, but it is still passed to the native layer.
    for toolChoice in Self.allToolChoices {
      let conversation = try await self.engine.createConversation(with: ConversationConfig())
      let response = try await conversation.sendMessage(Message("Hello"), toolChoice: toolChoice)
      XCTAssertFalse(response.contents.isEmpty, "toolChoice: \(toolChoice)")
    }
  }

  func testSendMessageStreamWithToolChoice() async throws {
    // Without tools, the tool choice is not used, but it is still passed to the native layer.
    for toolChoice in Self.allToolChoices {
      let conversation = try await self.engine.createConversation(with: ConversationConfig())
      var chunkCount = 0
      for try await _ in conversation.sendMessageStream(Message("Hello"), toolChoice: toolChoice) {
        chunkCount += 1
      }
      XCTAssertGreaterThan(chunkCount, 0, "toolChoice: \(toolChoice)")
    }
  }

  func testSendMessageWithInvalidToolChoiceThrows() async throws {
    let conversation = try await self.engine.createConversation(with: ConversationConfig())
    do {
      _ = try await conversation.sendMessage(
        Message("Hello"), toolChoice: .forcedFunction(name: ""))
      XCTFail("Expected an error for a forced function without a name.")
    } catch LiteRTLMError.conversation(.invalidResponse(let details)) {
      XCTAssertTrue(
        details.contains("litert_lm_conversation_optional_args_set_tool_choice"), details)
      XCTAssertEqual(
        LiteRTLMError.conversation(.invalidResponse(details)).statusCode, .invalidArgument)
    }
  }

  func testSendMessageStreamWithInvalidToolChoiceThrows() async throws {
    let conversation = try await self.engine.createConversation(with: ConversationConfig())
    do {
      for try await _ in conversation.sendMessageStream(
        Message("Hello"), toolChoice: .allowedTools(names: []))
      {
        XCTFail("Expected an error for allowed tools without names, but got a chunk.")
      }
      XCTFail("Expected an error for allowed tools without names.")
    } catch LiteRTLMError.conversation(.invalidResponse(let details)) {
      XCTAssertTrue(
        details.contains("litert_lm_conversation_optional_args_set_tool_choice"), details)
      XCTAssertEqual(
        LiteRTLMError.conversation(.invalidResponse(details)).statusCode, .invalidArgument)
    }
  }

  func testConversationTeardownAndEngineRetentionDoesNotCrash() async throws {
    // swift-format-ignore
    let modelResource =
      "runtime/testdata/test_lm.litertlm"
    var localEngine: Engine? = Engine(
      engineConfig: try EngineConfig(
        modelPath: testDataPath(forResource: modelResource),
        maxNumTokens: 10,
        cacheDir: NSTemporaryDirectory()
      )
    )
    try await localEngine?.initialize()
    var localConversation: Conversation? = try await localEngine?.createConversation()
    XCTAssertTrue(localConversation?.isAlive == true)

    // Release local reference to localEngine.
    // Because localConversation holds a strong reference to localEngine, localEngine will remain alive.
    localEngine = nil
    XCTAssertTrue(localConversation?.isAlive == true)

    // Releasing localConversation triggers Conversation.deinit, which sets handle = nil before litert_lm_conversation_delete,
    // and then releases localEngine, triggering Engine.deinit, setting handle = nil before litert_lm_engine_delete without crashing.
    localConversation = nil
  }

  private struct TestFailure: Error, CustomStringConvertible {
    let description: String
    init(_ message: String) { description = message }
  }

  private func require(_ condition: Bool, _ message: String) throws {
    if !condition { throw TestFailure(message) }
  }

  /// A one-shot checkpoint. A nil result means the producer ended before arriving.
  private final class Event: @unchecked Sendable {
    fileprivate let ready = DispatchGroup()
    private let lock = NSLock()
    private var result: Int?
    init() { ready.enter() }

    func reached(by deadline: DispatchTime = .now()) -> Bool {
      ready.wait(timeout: deadline) == .success
    }

    func resolve(_ value: Int? = 1) {
      lock.withLock {
        guard !reached() else { return }
        result = value
        ready.leave()
      }
    }

    @discardableResult
    func wait(_ name: String, until deadline: DispatchTime) throws -> Int {
      guard ready.wait(timeout: deadline) == .success else {
        throw TestFailure("Missing checkpoint '\(name)': timed out")
      }
      guard let value = lock.withLock({ result }) else {
        throw TestFailure("Missing checkpoint '\(name)': producer finished early")
      }
      return value
    }
  }

  private final class Scenario: @unchecked Sendable {
    let deadline = DispatchTime.now() + 60
    let arrival = Event(), release = Event()
    let workers = DispatchGroup()
    private let lock = NSLock()
    private var stopped = false
    private var failure: String?

    func admit() throws {
      guard lock.withLock({ !stopped }), DispatchTime.now() < deadline else {
        throw CancellationError()
      }
    }

    // Check on the engine's executor so queued fixture work also sees a timeout.
    func conversation(
      on engine: isolated Engine, config: ConversationConfig? = nil, initialize: Bool = false
    ) throws -> Conversation {
      if initialize {
        try admit()
        try engine.initialize()
      }
      try admit()
      return try engine.createConversation(with: config)
    }

    func stop(_ error: Error? = nil) {
      lock.withLock {
        if !stopped { failure = error.map { String(describing: $0) } }
        stopped = true
      }
      release.resolve(0)
      arrival.resolve(nil)
    }

    var issue: String? { lock.withLock { failure } }

    func wait(_ event: Event, _ name: String) throws -> Int {
      let value = try event.wait(name, until: min(deadline, .now() + 8))
      try admit()
      return value
    }

    func hold(_ name: String, snapshot: Int = 0) -> Bool {
      arrival.resolve(snapshot)
      do {
        guard try release.wait("release \(name)", until: min(deadline, .now() + 24)) == 1 else {
          return false
        }
        try admit()
        return true
      } catch { stop(error); return false }
    }

    @discardableResult
    func start(
      until checkpoint: Event, on queue: DispatchQueue = .global(),
      _ body: @escaping @Sendable () throws -> Void
    ) throws -> Event {
      let done = Event()
      try lock.withLock {
        guard !stopped, DispatchTime.now() < deadline else { throw CancellationError() }
        workers.enter()
      }
      queue.async {
        defer { checkpoint.resolve(nil); done.resolve(); self.workers.leave() }
        do { try self.admit(); try body() } catch { self.stop(error) }
      }
      return done
    }

    func join() throws {
      if workers.wait(timeout: deadline) == .timedOut {
        throw TestFailure("Timed out joining close workers")
      }
    }
  }

  private func runCloseCase(
    _ name: String = #function, _ body: @escaping (Scenario) async throws -> Void
  ) async {
    let s = Scenario()
    let finished = XCTestExpectation(description: name)
    let task = Task {
      defer { finished.fulfill() }
      do { try s.admit(); try await body(s) } catch { s.stop(error) }
    }
    let now = DispatchTime.now().uptimeNanoseconds
    let remaining = Double(max(now, s.deadline.uptimeNanoseconds) - now) / 1e9
    let result = await XCTWaiter.fulfillment(of: [finished], timeout: remaining)
    let timedOut = result != .completed || DispatchTime.now() >= s.deadline
    s.stop()
    if timedOut {
      task.cancel()
      XCTFail("Timed out waiting for native work in \(name)")
      // A native call can ignore cancellation. Leave only the expired budget for cleanup.
    }
    do {
      try s.join()
    } catch {
      if !timedOut { XCTFail("\(name): \(error)") }
    }
    if !timedOut, let issue = s.issue { XCTFail("\(name): \(issue)") }
  }

  private func expectError(
    _ expected: LiteRTLMError, _ body: () async throws -> Void
  ) async throws {
    do { try await body(); throw TestFailure("Expected \(expected), operation succeeded") }
    catch let actual as LiteRTLMError {
      try require(actual == expected, "Expected \(expected), got \(actual)")
    }
  }

  private func closeAndCheckDelete(_ conversation: Conversation, _ s: Scenario) throws {
    try s.admit()
    var deletes = 0
    conversation.nativeHandle.close(delete: { handle in
      litert_lm_conversation_delete(handle)
      deletes += 1
    })
    try require(deletes == 1 && !conversation.isAlive, "Expected one completed native delete")
  }

  func testCloseWaitsForTerminalCallback() async {
    await runCloseCase { [self] s in
      let conversation = try await s.conversation(on: engine)
      let owner = conversation.nativeHandle
      let left = Event(), draining = Event(), deleted = Event()
      try s.admit()
      try owner.startStream { _ in }
      s.workers.enter()
      s.release.ready.notify(queue: .global()) {
        left.resolve()
        owner.endStream()
        s.workers.leave()
      }
      try s.start(until: draining) {
        defer { withExtendedLifetime(conversation) {} }
        owner.close(willWait: { if $0 == .terminal { draining.resolve() } }, delete: { handle in
          if !left.reached() {
            s.stop(TestFailure("Delete entered before registration completion"))
          }
          litert_lm_conversation_delete(handle)
          deleted.resolve()
        })
      }
      _ = try s.wait(draining, "terminal drain")
      s.release.resolve()
      try s.join()
      try require(deleted.reached(), "Native delete did not complete")
    }
  }

  func testConcurrentClosesRacingSendDeleteOnce() async {
    await runCloseCase { [self] s in
      let conversation = try await s.conversation(on: engine)
      let deleted = Event(), waiting = Event()
      try s.start(until: s.arrival) {
        conversation.nativeHandle.close(delete: { handle in
          _ = s.hold("native delete")
          litert_lm_conversation_delete(handle)
          deleted.resolve()
        })
      }
      _ = try s.wait(s.arrival, "native delete entered")
      let second = try s.start(until: waiting) {
        conversation.nativeHandle.close(willWait: { if $0 == .deletion { waiting.resolve() } })
        try self.require(deleted.reached(), "Second close returned before deletion")
      }
      _ = try s.wait(waiting, "second closer waiting for deletion")
      try await expectError(.conversation(.notAlive)) {
        try s.admit()
        _ = try await conversation.sendMessage(Message("Hello"))
      }
      try require(!second.reached(by: min(s.deadline, .now() + .milliseconds(100))),
        "Second close returned before deletion")
      s.release.resolve()
      try s.join()
      try require(deleted.reached(), "Winning delete did not complete")
    }
  }

  func testCloseWaitsForBlockingSend() async {
    await runCloseCase { [self] s in
      let conversation = try await s.conversation(on: engine)
      let owner = conversation.nativeHandle
      let sendQueue = DispatchQueue(label: "ConversationTests.blockingSend")
      let returned = Event(), waiting = Event(), deleted = Event()
      try s.start(until: s.arrival, on: sendQueue) {
        try owner.withHandle { handle in
          guard s.hold("admitted send") else { return }
          var response: OpaquePointer?
          try s.admit()
          let status = litert_lm_conversation_send_message(
            handle, #"{"role":"user","content":[{"type":"text","text":"Hello"}]}"#,
            nil, nil, &response)
          guard status == kLiteRtLmStatusOk, let response else {
            throw TestFailure("Native send failed")
          }
          defer { litert_lm_json_response_delete(response) }
          try s.admit()
          var json: UnsafePointer<CChar>?
          guard litert_lm_json_response_get_string(response, &json) == kLiteRtLmStatusOk,
            let json
          else {
            throw TestFailure("Missing native response")
          }
          let reply = try Conversation.jsonToMessage(String(cString: json))
          try self.require(
            !reply.contents.isEmpty && reply.finishReason != nil, "Incomplete blocking reply")
          returned.resolve()
        }
      }
      _ = try s.wait(s.arrival, "blocking send admitted")
      try require(conversation.isAlive, "Sender lost its live conversation")
      try s.admit()
      try conversation.cancel()
      try require(conversation.isAlive, "Idle stream cancel closed an admitted blocking send")
      try s.start(until: waiting) {
        owner.close(willWait: { if $0 == .nativeCall { waiting.resolve() } }, delete: { handle in
          if !returned.reached() {
            s.stop(TestFailure("Delete entered during an admitted blocking send"))
          }
          // Transfer the pointer and its engine lifetime to the sender's serial queue,
          // even on abort.
          sendQueue.async(group: s.workers, execute: DispatchWorkItem {
            withExtendedLifetime(conversation) { litert_lm_conversation_delete(handle) }
            deleted.resolve()
          })
        })
      }
      _ = try s.wait(waiting, "close waiting for blocking send")
      s.release.resolve()
      try s.join()
      try require(deleted.reached(), "Sender's queue did not delete the handle")
    }
  }

  /// Park at the second native chunk or at the first pending-tool handoff.
  private final class GatedTurn: Conversation.StreamContext {
    let scenario: Scenario
    let followup = Event()
    private var chunks = 0
    private var atHandoff = false

    init(_ scenario: Scenario, _ conversation: Conversation, _ format: ResponseFormat?,
      _ continuation: AsyncThrowingStream<Message, Error>.Continuation) {
      self.scenario = scenario
      super.init(continuation: continuation, conversation: conversation, responseFormat: format)
    }

    override var chunkError: Error? {
      get {
        chunks += 1
        if atHandoff { followup.resolve() }
        if responseFormat == nil && chunks == 2 && !scenario.hold("stream callback") {
          super.chunkError = TestFailure("Stream callback gate closed")
          continuation.finish(throwing: super.chunkError)
        }
        return super.chunkError
      }
      set { super.chunkError = newValue }
    }

    override var toolCallCount: Int {
      get {
        if !atHandoff && responseFormat != nil {
          atHandoff = true
          guard scenario.hold("tool handoff", snapshot: pendingToolCalls.count) else {
            return recurringToolCallLimit
          }
        }
        return super.toolCallCount
      }
      set { super.toolCallCount = newValue }
    }
  }

  private func gatedTurn(
    _ s: Scenario, _ conversation: Conversation, _ message: Message,
    format: ResponseFormat? = nil, maxOutputTokens: Int? = nil, seed: Int = 0
  ) throws -> (GatedTurn, AsyncThrowingStream<Message, Error>) {
    let (stream, continuation) = AsyncThrowingStream<Message, Error>.makeStream()
    let context = GatedTurn(s, conversation, format, continuation)
    context.toolCallCount = seed
    continuation.onTermination = { _ in s.arrival.resolve(nil); s.release.resolve(0) }
    try s.admit()
    try conversation.sendToStream(
      messageJson: message.toJson, maxOutputTokens: maxOutputTokens,
      responseFormat: format, context: context)
    return (context, stream)
  }

  func testCloseReleasesSessionWhenIdleOrStreaming() async {
    await runCloseCase { [self] s in
      let closed = try await s.conversation(on: engine)
      defer { withExtendedLifetime(closed) {} }
      try require(closed.isAlive, "Fresh wrapper was already closed")
      try s.admit()
      closed.close()
      try require(!closed.isAlive, "First public close left wrapper alive")
      try s.admit()
      closed.close()
      try require(!closed.isAlive, "Repeated public close left wrapper alive")
      let invalid = ResponseFormat.regex(pattern: "hello")
      try await expectError(.conversation(.notAlive)) {
        try s.admit()
        _ = try await closed.sendMessage(Message("Hello"), responseFormat: invalid)
      }
      for format in [nil, invalid] {
        try await expectError(.conversation(.notAlive)) {
          try s.admit()
          var it = closed.sendMessageStream(Message("Hello"), responseFormat: format)
            .makeAsyncIterator()
          _ = try await it.next()
        }
      }
      let idle = try await s.conversation(on: engine)
      defer { withExtendedLifetime(idle) {} }
      try closeAndCheckDelete(idle, s)
      let nextIdle = try await s.conversation(on: engine)
      try s.admit()
      let idleReply = try await nextIdle.sendMessage(Message("Hello"))
      try require(!idleReply.contents.isEmpty, "Next wrapper did not answer after idle delete")

      try s.admit()
      nextIdle.close()
      let conversation = try await s.conversation(on: engine)
      defer { s.release.resolve(0); conversation.close() }
      let (_, stream) = try gatedTurn(s, conversation, Message("How are you"))
      _ = try s.wait(s.arrival, "second stream chunk")
      let draining = Event()
      try s.start(until: draining) {
        conversation.nativeHandle.close(willWait: { if $0 == .terminal { draining.resolve() } })
      }
      _ = try s.wait(draining, "active stream drain")
      s.release.resolve()
      try s.join()
      var it = stream.makeAsyncIterator()
      let first = try await it.next()
      try require(first?.contents.isEmpty == false, "Expected buffered content")
      try require(conversation.nativeHandle.wasCancelled, "Close did not cancel the active stream")
      try await expectCancelledDecode { while try await it.next() != nil {} }
      let next = try await s.conversation(on: engine)
      try s.admit()
      let reply = try await next.sendMessage(Message("Hello"))
      try require(!reply.contents.isEmpty, "Next wrapper did not answer after active close")
    }
  }

  private func expectCancelledDecode(_ read: () async throws -> Void) async throws {
    do { try await read(); throw TestFailure("Expected cancellation of the active decode") }
    catch LiteRTLMError.conversation(.cancelled) {}
  }

  func testUserSendAfterSuccessfulStreamCancel() async {
    await runCloseCase { [self] s in
      let conversation = try await s.conversation(on: engine)
      defer { s.release.resolve(0); conversation.close() }
      let (_, stream) = try gatedTurn(s, conversation, Message("Hello"))
      _ = try s.wait(s.arrival, "second stream chunk")
      try s.admit()
      try conversation.cancel()
      s.release.resolve()
      try require(!conversation.isAlive, "Cancelled conversation still admits work")
      try await expectError(.conversation(.notAlive)) {
        try s.admit()
        _ = try await conversation.sendMessage(Message("Hello"))
      }
      try await expectError(.conversation(.notAlive)) {
        try s.admit()
        try conversation.nativeHandle.withHandle { _ in
          throw TestFailure("Native admission after cancel")
        }
      }
      try await expectCancelledDecode { for try await _ in stream {} }
      try closeAndCheckDelete(conversation, s)
    }
  }

  func testUserCancelAtToolHandoff() async {
    await runCloseCase { try await self.checkCancelledToolHandoff($0, seed: 0) }
  }

  func testCancelAtRecurringToolLimit() async {
    await runCloseCase {
      try await self.checkCancelledToolHandoff($0, seed: recurringToolCallLimit)
    }
  }

  private func checkCancelledToolHandoff(_ s: Scenario, seed: Int) async throws {
    let receipt = try ToolReceipt()
    // swift-format-ignore
    let modelResource =
      "runtime/testdata/fake_gemma4.litertlm"
    let fixture = testDataPath(forResource: modelResource)
    let local = Engine(engineConfig: try EngineConfig(
      modelPath: fixture, maxNumTokens: 160, cacheDir: NSTemporaryDirectory()))
    let call = ToolCall(name: CountingTool.name, id: "", arguments: [:])
    let conversation = try await s.conversation(on: local, config: ConversationConfig(
      initialMessages: [Message("Hello"), Message(contents: [], role: .model, toolCalls: [call])],
      tools: [CountingTool()], enableResponseFormat: true), initialize: true)
    defer { s.release.resolve(0); conversation.close() }
    let (gate, stream) = try gatedTurn(s, conversation,
      Message(contents: [.toolResponse(name: CountingTool.name, response: "done")], role: .tool),
      format: receipt.format, seed: seed)
    let pending = try s.wait(s.arrival, "pending tool handoff")
    try require(pending == 1, "Expected exactly one pending tool")
    try s.admit()
    try conversation.cancel()
    s.release.resolve()
    var end: LiteRTLMError?
    do { for try await _ in stream {} } catch let error as LiteRTLMError { end = error }
    try require(try receipt.runs == 0, "A pending tool ran after cancellation")
    try require(!gate.followup.reached(), "Callback from a subsequent native registration")
    try require(
      end == .conversation(.cancelled),
      "Expected cancellation at handoff, got \(String(describing: end))")
    try require(
      end?.statusCode == .cancelled,
      "Expected status code CANCELLED at handoff, got \(String(describing: end?.statusCode))")
    try closeAndCheckDelete(conversation, s)
  }

  func testStreamHoldingLastConversationReferenceDoesNotBlockNextStream() async throws {
    // Only the stream holds this conversation, so its last reference falls when the stream ends.
    let stream = try await self.engine.createConversation().sendMessageStream(Message("Hello"))
    for try await _ in stream {}

    // The next stream of the engine finishes only if the engine's callback thread is free.
    let next = try await self.engine.createConversation()
    let finished = expectation(description: "The next stream finished.")
    Task.detached {
      do {
        for try await _ in next.sendMessageStream(Message("Hello")) {}
      } catch {
        XCTFail("The next stream threw: \(error)")
      }
      finished.fulfill()
    }
    await fulfillment(of: [finished], timeout: 60)
  }

  // In the next test the stream holds the conversation's last reference when it ends. That
  // reference must not be dropped inside the stream's callback: deleting the conversation there
  // waits for the callback's own task, holds the callback thread that every conversation of the
  // engine shares for up to 10 minutes, and the next conversation gets no reply until then.

  func testStreamWhoseReaderIsCancelledDoesNotHoldTheEngine() async throws {
    var conversation: Conversation? = try await self.engine.createConversation(
      with: ConversationConfig())
    let stream = conversation!.sendMessageStream(Message("How are you"))
    conversation = nil

    let reader = Task {
      for try await _ in stream {
        withUnsafeCurrentTask { $0?.cancel() }
      }
    }
    _ = await reader.result

    try await assertNextConversationAnswers(on: self.engine)
  }

  /// A new conversation of `engine` answers within a minute.
  private func assertNextConversationAnswers(on engine: Engine) async throws {
    let next = try await engine.createConversation(with: ConversationConfig())
    let answered = expectation(description: "the next conversation answers")
    Task {
      do {
        let response = try await next.sendMessage(Message("How are you"))
        XCTAssertFalse(response.contents.isEmpty)
      } catch {
        XCTFail("The next conversation threw: \(error)")
      }
      answered.fulfill()
    }
    await fulfillment(of: [answered], timeout: 60)
  }

  // ToolManager decodes fresh tool instances. The constrained call carries this test's receipt ID.
  private final class ToolReceipt {
    let id = UUID()
    static func url(_ id: UUID) -> URL {
      FileManager.default.temporaryDirectory.appendingPathComponent("counting-\(id.uuidString)")
    }
    init() throws { try Data().write(to: Self.url(id), options: .withoutOverwriting) }
    deinit { try? FileManager.default.removeItem(at: Self.url(id)) }
    var runs: Int { get throws { try Data(contentsOf: Self.url(id)).count } }
    var format: ResponseFormat {
      .regex(
        pattern:
          #"<\|tool_call>call:counting\{receipt:<\|"\|>\#(id.uuidString)<\|"\|>\}<tool_call\|>"#)
    }
  }

  private struct CountingTool: Tool {
    static let name = "counting"
    static let description = "A tool that counts its runs."
    @ToolParam(description: "Receipt ID") var receipt: String
    func run() async throws -> Any {
      guard let id = UUID(uuidString: receipt) else { throw TestFailure("Invalid tool receipt") }
      let file = try FileHandle(forWritingTo: ToolReceipt.url(id))
      defer { try? file.close() }
      try file.seekToEnd()
      try file.write(contentsOf: Data([1]))
      return "done"
    }
  }

  func testStreamRunsToolCallAfterItsConversationIsReleased() async throws {
    // swift-format-ignore
    let modelResource =
      "runtime/testdata/fake_gemma4.litertlm"
    let localEngine = Engine(
      engineConfig: try EngineConfig(
        modelPath: testDataPath(forResource: modelResource),
        maxNumTokens: 160,
        cacheDir: NSTemporaryDirectory()
      )
    )
    try await localEngine.initialize()
    let toolCall = ToolCall(name: CountingTool.name, id: "", arguments: [:])
    var conversation: Conversation? = try await localEngine.createConversation(
      with: ConversationConfig(
        initialMessages: [
          Message("Hello"),
          Message(contents: [], role: .model, toolCalls: [toolCall]),
        ],
        tools: [CountingTool()], enableResponseFormat: true))
    let receipt = try ToolReceipt()

    // With tools, a response format applies only to a tool response. This one makes the model call
    // the tool, so the stream needs its conversation after the caller has released it.
    let stream = conversation!.sendMessageStream(
      Message(contents: [.toolResponse(name: CountingTool.name, response: "done")], role: .tool),
      responseFormat: receipt.format)
    conversation = nil
    // This test checks that the tool ran, not how the stream ended.
    _ = await Task { for try await _ in stream {} }.result

    XCTAssertGreaterThan(try receipt.runs, 0)
    try await assertNextConversationAnswers(on: localEngine)
  }

  private func makeFakeGemma4Engine() async throws -> Engine {
    // swift-format-ignore
    let modelResource =
      "runtime/testdata/fake_gemma4.litertlm"
    let localEngine = Engine(
      engineConfig: try EngineConfig(
        modelPath: testDataPath(forResource: modelResource),
        maxNumTokens: 160,
        cacheDir: NSTemporaryDirectory()
      )
    )
    try await localEngine.initialize()
    return localEngine
  }

  func testStreamHandsToolCallsToCallerWithoutAutomaticToolCalling() async throws {
    let localEngine = try await makeFakeGemma4Engine()
    let conversation = try await localEngine.createConversation(
      with: ConversationConfig(
        tools: [CountingTool()],
        automaticToolCalling: false,
        enableResponseFormat: true))
    defer { withExtendedLifetime(conversation) {} }
    let receipt = try ToolReceipt()

    // With automatic tool calling off, the stream yields the model's tool calls to the caller,
    // emits the end-of-turn message with `finishReason`, and finishes without running the tool.
    let stream = conversation.sendMessageStream(
      Message("Hello"),
      responseFormat: receipt.format)
    var messages: [Message] = []
    for try await message in stream {
      messages.append(message)
    }

    let toolCalls = messages.flatMap(\.toolCalls)
    XCTAssertEqual(toolCalls.map(\.name), [CountingTool.name])
    XCTAssertEqual(toolCalls.first?.arguments["receipt"] as? String, receipt.id.uuidString)
    XCTAssertEqual(try receipt.runs, 0)
    XCTAssertTrue(messages.dropLast().allSatisfy { $0.finishReason == nil })
    let endOfTurn = try XCTUnwrap(messages.last)
    XCTAssertTrue(endOfTurn.contents.isEmpty)
    XCTAssertTrue(endOfTurn.toolCalls.isEmpty)
    XCTAssertEqual(endOfTurn.role, .model)
    XCTAssertNotNil(endOfTurn.finishReason)
    XCTAssertTrue(conversation.isAlive)
    try await assertNextConversationAnswers(on: localEngine)
  }

  func testStreamWithTextAndToolCallWithoutAutomaticToolCalling() async throws {
    let localEngine = try await makeFakeGemma4Engine()
    let conversation = try await localEngine.createConversation(
      with: ConversationConfig(
        tools: [CountingTool()],
        automaticToolCalling: false,
        enableResponseFormat: true))
    defer { withExtendedLifetime(conversation) {} }
    let receipt = try ToolReceipt()

    // Emit text before the tool call; each tool call must be yielded once (never duplicated)
    // and followed by the content-less end-of-turn message.
    let stream = conversation.sendMessageStream(
      Message("Hello"),
      responseFormat: .regex(
        pattern:
          #"Checking\.<\|tool_call>call:counting\{receipt:<\|"\|>\#(receipt.id.uuidString)<\|"\|>\}<tool_call\|>"#
      ))
    var messages: [Message] = []
    for try await message in stream {
      messages.append(message)
    }

    XCTAssertEqual(messages.map(\.toString).joined(), "Checking.")
    let toolCalls = messages.flatMap(\.toolCalls)
    XCTAssertEqual(toolCalls.count, 1)
    XCTAssertEqual(toolCalls.first?.name, CountingTool.name)
    XCTAssertEqual(toolCalls.first?.arguments["receipt"] as? String, receipt.id.uuidString)
    XCTAssertEqual(try receipt.runs, 0)
    XCTAssertTrue(messages.dropLast().allSatisfy { $0.finishReason == nil })
    let endOfTurn = try XCTUnwrap(messages.last)
    XCTAssertTrue(endOfTurn.contents.isEmpty)
    XCTAssertTrue(endOfTurn.toolCalls.isEmpty)
    XCTAssertEqual(endOfTurn.role, .model)
    XCTAssertNotNil(endOfTurn.finishReason)
  }

  func testStreamWithMultipleToolCallsWithoutAutomaticToolCalling() async throws {
    let localEngine = try await makeFakeGemma4Engine()
    let conversation = try await localEngine.createConversation(
      with: ConversationConfig(
        tools: [CountingTool()],
        automaticToolCalling: false,
        enableResponseFormat: true))
    defer { withExtendedLifetime(conversation) {} }

    // If `CountingTool` were invoked automatically, non-UUID receipts would throw.
    let stream = conversation.sendMessageStream(
      Message("Hello"),
      responseFormat: .regex(
        pattern:
          #"<\|tool_call>call:counting\{receipt:<\|"\|>first<\|"\|>\}<tool_call\|><\|tool_call>call:counting\{receipt:<\|"\|>second<\|"\|>\}<tool_call\|>"#
      ))
    var messages: [Message] = []
    for try await message in stream {
      messages.append(message)
    }

    let toolCalls = messages.flatMap(\.toolCalls)
    XCTAssertEqual(toolCalls.map(\.name), [CountingTool.name, CountingTool.name])
    XCTAssertEqual(
      toolCalls.compactMap { $0.arguments["receipt"] as? String }, ["first", "second"])
    XCTAssertTrue(messages.dropLast().allSatisfy { $0.finishReason == nil })
    let endOfTurn = try XCTUnwrap(messages.last)
    XCTAssertTrue(endOfTurn.contents.isEmpty)
    XCTAssertTrue(endOfTurn.toolCalls.isEmpty)
    XCTAssertEqual(endOfTurn.role, .model)
    XCTAssertNotNil(endOfTurn.finishReason)
  }

  func testSendMessageHandsToolCallsToCallerWithoutAutomaticToolCalling() async throws {
    let localEngine = try await makeFakeGemma4Engine()
    let conversation = try await localEngine.createConversation(
      with: ConversationConfig(
        tools: [CountingTool()],
        automaticToolCalling: false,
        enableResponseFormat: true))
    defer { withExtendedLifetime(conversation) {} }
    let receipt = try ToolReceipt()

    let response = try await conversation.sendMessage(
      Message("Hello"),
      responseFormat: receipt.format)

    XCTAssertEqual(response.toolCalls.map(\.name), [CountingTool.name])
    XCTAssertEqual(
      response.toolCalls.first?.arguments["receipt"] as? String, receipt.id.uuidString)
    XCTAssertEqual(try receipt.runs, 0)
    XCTAssertNotNil(response.finishReason)
  }

  func testClonedConversationPreservesAutomaticToolCallingFalseInStream() async throws {
    let localEngine = try await makeFakeGemma4Engine()
    let conversation = try await localEngine.createConversation(
      with: ConversationConfig(
        tools: [CountingTool()],
        automaticToolCalling: false,
        enableResponseFormat: true))
    let cloned = try conversation.clone()
    defer {
      withExtendedLifetime(conversation) {}
      withExtendedLifetime(cloned) {}
    }
    let receipt = try ToolReceipt()

    var messages: [Message] = []
    for try await message in cloned.sendMessageStream(
      Message("Hello"),
      responseFormat: receipt.format)
    {
      messages.append(message)
    }

    let toolCalls = messages.flatMap(\.toolCalls)
    XCTAssertEqual(toolCalls.map(\.name), [CountingTool.name])
    XCTAssertEqual(toolCalls.first?.arguments["receipt"] as? String, receipt.id.uuidString)
    XCTAssertEqual(try receipt.runs, 0)
    XCTAssertTrue(messages.dropLast().allSatisfy { $0.finishReason == nil })
    let endOfTurn = try XCTUnwrap(messages.last)
    XCTAssertTrue(endOfTurn.contents.isEmpty)
    XCTAssertTrue(endOfTurn.toolCalls.isEmpty)
    XCTAssertNotNil(endOfTurn.finishReason)
  }

  func testCloneConversationSucceeds() async throws {
    let template = """
      {{ bos_token }}{% for message in messages %}{{ message.content[0].text }}{% endfor %}
      """
    let config = ConversationConfig(
      samplerConfig: try SamplerConfig(topK: 1, topP: 1.0, temperature: 0.0, seed: 42),
      enableResponseFormat: true,
      visualTokenBudget: 10,
      chatTemplate: template
    )
    let conversation = try await self.engine.createConversation(with: config)
    XCTAssertTrue(conversation.isAlive)

    let firstResponse = try await conversation.sendMessage(Message("Hello"), maxOutputTokens: 2)
    XCTAssertFalse(firstResponse.contents.isEmpty)
    let tokenCountAfterFirst = try conversation.getTokenCount()
    XCTAssertGreaterThan(tokenCountAfterFirst, 0)

    let cloned = try conversation.clone()
    XCTAssertTrue(cloned.isAlive)
    XCTAssertEqual(try cloned.getTokenCount(), tokenCountAfterFirst)
    XCTAssertEqual(
      try cloned.renderMessageIntoString(Message("world", role: .user)),
      try conversation.renderMessageIntoString(Message("world", role: .user))
    )

    let origSecond = try await conversation.sendMessage(Message("world"), maxOutputTokens: 2)
    let clonedSecond = try await cloned.sendMessage(Message("world"), maxOutputTokens: 2)
    XCTAssertEqual(origSecond.toString, clonedSecond.toString)
  }

  func testCloneConversationWorksAfterOriginalDeallocated() async throws {
    var original: Conversation? = try await self.engine.createConversation()
    XCTAssertTrue(original?.isAlive == true)

    _ = try await original!.sendMessage(Message("Hello"), maxOutputTokens: 2)
    let cloned = try original!.clone()
    XCTAssertTrue(cloned.isAlive)

    original = nil

    let response = try await cloned.sendMessage(Message("world"), maxOutputTokens: 2)
    XCTAssertFalse(response.contents.isEmpty)
  }

  /// Multi-prefill Jinja template using `<start_of_turn>`/`<end_of_turn>` markers for
  /// `test_lm.litertlm`. `test_lm_multi_prefill.litertlm` only exposes a static 160-token prefill
  /// signature and cannot run a second prefill once KV cache entries are consumed.
  private static let multiPrefillTemplate = """
    {%- if not is_appending_to_prefill -%}
      {%- for msg in messages -%}
        {{- '<start_of_turn>' + msg.role + '\\n' -}}
        {%- for item in msg.content -%}
          {%- if item.type == 'text' -%}{{ item.text }}{%- endif -%}
        {%- endfor -%}
        {{- '<end_of_turn>\\n' -}}
      {%- endfor -%}
    {%- else -%}
      {%- if is_first_part -%}{{- '<start_of_turn>' + message.role + '\\n' -}}{%- endif -%}
      {%- for item in message.content -%}
        {%- if item.type == 'text' -%}{{ item.text }}{%- endif -%}
      {%- endfor -%}
      {%- if is_last_part -%}{{- '<end_of_turn>\\n' -}}{%- endif -%}
    {%- endif -%}
    {%- if add_generation_prompt -%}{{- '<start_of_turn>model\\n' -}}{%- endif -%}
    """

  private func createInitializedEngine(
    modelPath: String? = nil,
    maxNumTokens: Int = 64
  ) async throws -> Engine {
    let localEngine = Engine(
      engineConfig: try EngineConfig(
        modelPath: modelPath ?? testModelPath,
        maxNumTokens: maxNumTokens,
        cacheDir: NSTemporaryDirectory()
      )
    )
    try await localEngine.initialize()
    return localEngine
  }

  private func createMultiPrefillConversation(
    systemMessage: Message? = nil,
    maxNumTokens: Int = 64
  ) async throws -> Conversation {
    let localEngine = try await createInitializedEngine(maxNumTokens: maxNumTokens)
    let config = ConversationConfig(
      systemMessage: systemMessage,
      chatTemplate: Self.multiPrefillTemplate
    )
    return try await localEngine.createConversation(with: config)
  }

  private func createEmbeddedMultiPrefillConversation(
    maxNumTokens: Int = 64
  ) async throws -> Conversation {
    let localEngine = try await createInitializedEngine(
      modelPath: testMultiPrefillModelPath,
      maxNumTokens: maxNumTokens
    )
    return try await localEngine.createConversation(with: ConversationConfig())
  }

  func testSendMessageWithHasPendingMessageThenDecode() async throws {
    let conversation = try await createMultiPrefillConversation(
      systemMessage: Message("You are a helpful assistant.")
    )
    XCTAssertEqual(try conversation.getTokenCount(), 0)

    // 1. Append first chunk without decoding.
    let firstResponse = try await conversation.sendMessage(
      Message("Hello"), hasPendingMessage: true)
    XCTAssertEqual(firstResponse.role, .model)
    XCTAssertTrue(firstResponse.contents.isEmpty)
    XCTAssertEqual(firstResponse.finishReason, "appended")
    let tokenCountAfterFirst = try conversation.getTokenCount()
    XCTAssertGreaterThan(tokenCountAfterFirst, 0)
    let benchmarkAfterFirst = try conversation.getBenchmarkInfo()
    XCTAssertGreaterThan(benchmarkAfterFirst.lastPrefillTokenCount, 0)
    XCTAssertEqual(benchmarkAfterFirst.lastDecodeTokenCount, 0)

    // 2. Append second chunk without decoding.
    let secondResponse = try await conversation.sendMessage(
      Message(" world"), hasPendingMessage: true)
    XCTAssertEqual(secondResponse.role, .model)
    XCTAssertTrue(secondResponse.contents.isEmpty)
    XCTAssertEqual(secondResponse.finishReason, "appended")
    let tokenCountAfterSecond = try conversation.getTokenCount()
    XCTAssertGreaterThan(tokenCountAfterSecond, tokenCountAfterFirst)
    let benchmarkAfterSecond = try conversation.getBenchmarkInfo()
    XCTAssertEqual(benchmarkAfterSecond.lastDecodeTokenCount, 0)

    // 3. Send final chunk with default hasPendingMessage == false to trigger decoding.
    let response = try await conversation.sendMessage(Message("!"), maxOutputTokens: 4)
    XCTAssertFalse(response.contents.isEmpty)
    XCTAssertNotNil(response.finishReason)
    XCTAssertNotEqual(response.finishReason, "appended")
    let benchmarkAfterDecode = try conversation.getBenchmarkInfo()
    XCTAssertGreaterThan(benchmarkAfterDecode.lastDecodeTokenCount, 0)
  }

  func testSendMessageWithHasPendingMessageThenEmptyDecodeTrigger() async throws {
    let conversation = try await createMultiPrefillConversation()

    let appended = try await conversation.sendMessage(
      Message("Hello world"), hasPendingMessage: true)
    XCTAssertEqual(appended.finishReason, "appended")
    XCTAssertTrue(appended.contents.isEmpty)
    XCTAssertEqual(try conversation.getBenchmarkInfo().lastDecodeTokenCount, 0)

    // Sending an empty text message with hasPendingMessage == false triggers decoding.
    let response = try await conversation.sendMessage(Message(""), maxOutputTokens: 4)
    XCTAssertFalse(response.contents.isEmpty)
    XCTAssertNotNil(response.finishReason)
    XCTAssertNotEqual(response.finishReason, "appended")
    XCTAssertGreaterThan(try conversation.getBenchmarkInfo().lastDecodeTokenCount, 0)
  }

  func testSendMessageStreamWithHasPendingMessageThenDecode() async throws {
    let conversation = try await createMultiPrefillConversation()

    var firstChunks: [Message] = []
    for try await chunk in conversation.sendMessageStream(
      Message("Hello"), hasPendingMessage: true)
    {
      firstChunks.append(chunk)
    }
    XCTAssertEqual(firstChunks.count, 1)
    let firstEnd = try XCTUnwrap(firstChunks.first)
    XCTAssertEqual(firstEnd.role, .model)
    XCTAssertTrue(firstEnd.contents.isEmpty)
    XCTAssertEqual(firstEnd.finishReason, "appended")
    let tokenCountAfterFirst = try conversation.getTokenCount()
    XCTAssertGreaterThan(tokenCountAfterFirst, 0)
    XCTAssertEqual(try conversation.getBenchmarkInfo().lastDecodeTokenCount, 0)

    var secondChunks: [Message] = []
    for try await chunk in conversation.sendMessageStream(
      Message(" world"), hasPendingMessage: true)
    {
      secondChunks.append(chunk)
    }
    XCTAssertEqual(secondChunks.count, 1)
    let secondEnd = try XCTUnwrap(secondChunks.first)
    XCTAssertEqual(secondEnd.role, .model)
    XCTAssertTrue(secondEnd.contents.isEmpty)
    XCTAssertEqual(secondEnd.finishReason, "appended")
    XCTAssertGreaterThan(try conversation.getTokenCount(), tokenCountAfterFirst)
    XCTAssertEqual(try conversation.getBenchmarkInfo().lastDecodeTokenCount, 0)

    var decodeChunks: [Message] = []
    for try await chunk in conversation.sendMessageStream(Message("!"), maxOutputTokens: 4) {
      decodeChunks.append(chunk)
    }
    XCTAssertGreaterThan(decodeChunks.count, 1)
    let endOfTurn = try XCTUnwrap(decodeChunks.last)
    XCTAssertTrue(endOfTurn.contents.isEmpty)
    XCTAssertNotNil(endOfTurn.finishReason)
    XCTAssertNotEqual(endOfTurn.finishReason, "appended")
    XCTAssertFalse(decodeChunks.dropLast().map(\.toString).joined().isEmpty)
    XCTAssertGreaterThan(try conversation.getBenchmarkInfo().lastDecodeTokenCount, 0)
  }

  func testSendMessageStreamWithHasPendingMessageThenEmptyDecodeTrigger() async throws {
    let conversation = try await createMultiPrefillConversation()

    var prefillChunks: [Message] = []
    for try await chunk in conversation.sendMessageStream(
      Message("Hello world"), hasPendingMessage: true)
    {
      prefillChunks.append(chunk)
    }
    XCTAssertEqual(prefillChunks.count, 1)
    XCTAssertEqual(prefillChunks.first?.finishReason, "appended")
    XCTAssertEqual(try conversation.getBenchmarkInfo().lastDecodeTokenCount, 0)

    var decodeChunks: [Message] = []
    for try await chunk in conversation.sendMessageStream(Message(""), maxOutputTokens: 4) {
      decodeChunks.append(chunk)
    }
    XCTAssertGreaterThan(decodeChunks.count, 1)
    let endOfTurn = try XCTUnwrap(decodeChunks.last)
    XCTAssertTrue(endOfTurn.contents.isEmpty)
    XCTAssertNotNil(endOfTurn.finishReason)
    XCTAssertNotEqual(endOfTurn.finishReason, "appended")
    XCTAssertFalse(decodeChunks.dropLast().map(\.toString).joined().isEmpty)
    XCTAssertGreaterThan(try conversation.getBenchmarkInfo().lastDecodeTokenCount, 0)
  }

  func testSendMessageWithHasPendingMessageAndExtraContext() async throws {
    let localEngine = try await createInitializedEngine()
    let extraPrefixTemplate = """
      {%- set items = [message] if (is_appending_to_prefill | default(false)) else messages -%}
      {%- for msg in items -%}
        {%- if extra_prefix is defined -%}{{ extra_prefix }}{%- endif -%}
        {{- msg['content'][0]['text'] -}}
      {%- endfor -%}
      """
    let config = ConversationConfig(chatTemplate: extraPrefixTemplate)
    let withoutContext = try await localEngine.createConversation(with: config)
    let withoutContextResponse = try await withoutContext.sendMessage(
      Message("Hi"), hasPendingMessage: true)
    XCTAssertEqual(withoutContextResponse.finishReason, "appended")
    let tokensWithoutContext = try withoutContext.getTokenCount()
    withoutContext.close()

    let withContext = try await localEngine.createConversation(with: config)
    defer { withContext.close() }
    let withContextResponse = try await withContext.sendMessage(
      Message("Hi"),
      extraContext: ["extra_prefix": "Extra context tokens: "],
      hasPendingMessage: true
    )
    XCTAssertEqual(withContextResponse.finishReason, "appended")
    let tokensWithContext = try withContext.getTokenCount()

    XCTAssertGreaterThan(tokensWithContext, tokensWithoutContext)
  }

  func testSendMessageAndStreamWithInvalidExtraContextThrows() async throws {
    let conversation = try await createMultiPrefillConversation()
    let invalidContexts: [[String: Any]] = [
      ["timestamp": Date()],
      ["url": try XCTUnwrap(URL(string: "https://example.com"))],
      ["nan": Double.nan],
    ]

    for extraContext in invalidContexts {
      do {
        _ = try await conversation.sendMessage(
          Message("Hello"), extraContext: extraContext, hasPendingMessage: true)
        XCTFail("Expected sendMessage(hasPendingMessage: true) to throw for non-JSON extraContext.")
      } catch LiteRTLMError.conversation(.invalidJson) {
        // Expected.
      }

      do {
        _ = try await conversation.sendMessage(Message("Hello"), extraContext: extraContext)
        XCTFail("Expected sendMessage to throw for non-JSON extraContext.")
      } catch LiteRTLMError.conversation(.invalidJson) {
        // Expected.
      }

      do {
        for try await _ in conversation.sendMessageStream(
          Message("Hello"), extraContext: extraContext, hasPendingMessage: true)
        {
          XCTFail(
            "Expected sendMessageStream(hasPendingMessage: true) to throw for non-JSON extraContext."
          )
        }
        XCTFail(
          "Expected sendMessageStream(hasPendingMessage: true) to throw for non-JSON extraContext."
        )
      } catch LiteRTLMError.conversation(.invalidJson) {
        // Expected.
      }

      do {
        for try await _ in conversation.sendMessageStream(
          Message("Hello"), extraContext: extraContext)
        {
          XCTFail("Expected sendMessageStream to throw for non-JSON extraContext.")
        }
        XCTFail("Expected sendMessageStream to throw for non-JSON extraContext.")
      } catch LiteRTLMError.conversation(.invalidJson) {
        // Expected.
      }
    }
  }

  func testSendMessageWithNonJsonMessageValueThrows() async throws {
    let conversation = try await createMultiPrefillConversation()
    let message = Message(
      contents: [.toolResponse(name: "tool", response: Date())],
      role: .tool
    )

    try await expectError(.conversation(.failedToSerializeMessage)) {
      _ = try await conversation.sendMessage(message, hasPendingMessage: true)
    }
    try await expectError(.conversation(.failedToSerializeMessage)) {
      for try await _ in conversation.sendMessageStream(message, hasPendingMessage: true) {}
    }
    try await expectError(.conversation(.failedToSerializeMessage)) {
      _ = try conversation.renderMessageIntoString(message)
    }
  }

  func testHasPendingMessageDuringActiveStreamThrowsAndSucceedsAfterStreamFinishes() async {
    await runCloseCase { [self] s in
      let localEngine = Engine(
        engineConfig: try EngineConfig(
          modelPath: testModelPath,
          maxNumTokens: 64,
          cacheDir: NSTemporaryDirectory()
        )
      )
      let config = ConversationConfig(chatTemplate: Self.multiPrefillTemplate)
      let conversation = try await s.conversation(on: localEngine, config: config, initialize: true)
      defer {
        s.release.resolve(0)
        conversation.close()
      }

      let (_, stream) = try gatedTurn(
        s, conversation, Message("How are you"), maxOutputTokens: 4)
      _ = try s.wait(s.arrival, "second stream chunk")

      try await self.expectError(.conversation(.turnInProgress)) {
        _ = try await conversation.sendMessage(Message("Concurrent"), hasPendingMessage: true)
      }

      try await self.expectError(.conversation(.turnInProgress)) {
        _ = try await conversation.sendMessage(Message("Concurrent"))
      }

      try await self.expectError(.conversation(.turnInProgress)) {
        for try await _ in conversation.sendMessageStream(
          Message("Concurrent"), hasPendingMessage: true)
        {}
      }

      try await self.expectError(.conversation(.turnInProgress)) {
        for try await _ in conversation.sendMessageStream(Message("Concurrent")) {}
      }

      s.release.resolve()
      for try await chunk in stream where chunk.finishReason != nil {
        break
      }

      let tokenCountBefore = try conversation.getTokenCount()
      let appended = try await conversation.sendMessage(
        Message("After stream"), hasPendingMessage: true)
      try self.require(
        appended.finishReason == "appended",
        "Expected finishReason == appended, got \(String(describing: appended.finishReason))")
      let tokenCountAfterSync = try conversation.getTokenCount()
      try self.require(
        tokenCountAfterSync > tokenCountBefore,
        "Expected sendMessage(hasPendingMessage: true) after stream to increase token count.")

      var streamChunks: [Message] = []
      for try await chunk in conversation.sendMessageStream(
        Message(" again"), hasPendingMessage: true)
      {
        streamChunks.append(chunk)
      }
      try self.require(
        streamChunks.count == 1 && streamChunks.first?.finishReason == "appended",
        "Expected single appended chunk from sendMessageStream(hasPendingMessage: true).")
      try self.require(
        try conversation.getTokenCount() > tokenCountAfterSync,
        "Expected sendMessageStream(hasPendingMessage: true) to increase token count.")
    }
  }

  func testHasPendingMessageDuringExclusiveTurnThrowsAndSucceedsAfterTurnEnds() async throws {
    let conversation = try await createEmbeddedMultiPrefillConversation()
    defer { conversation.close() }

    try conversation.nativeHandle.beginExclusiveTurn()
    try await expectError(.conversation(.turnInProgress)) {
      _ = try await conversation.sendMessage(Message("Concurrent"), hasPendingMessage: true)
    }
    try await expectError(.conversation(.turnInProgress)) {
      for try await _ in conversation.sendMessageStream(
        Message("Concurrent"), hasPendingMessage: true)
      {}
    }
    conversation.nativeHandle.endTurn()

    XCTAssertEqual(
      LiteRTLMError.conversation(.turnInProgress).errorDescription,
      "Another turn is in progress on the conversation.")
    XCTAssertEqual(
      LiteRTLMError.conversation(.turnInProgress).statusCode,
      .failedPrecondition)

    let appended = try await conversation.sendMessage(
      Message("After turn"), hasPendingMessage: true)
    XCTAssertEqual(appended.finishReason, "appended")
    XCTAssertGreaterThan(try conversation.getTokenCount(), 0)
  }

  func testConcurrentTurnsThrowImmediatelyWhileNativeCallHoldsCallLock() async {
    await runCloseCase { [self] s in
      let conversation = try await s.conversation(
        on: engine, config: ConversationConfig(chatTemplate: Self.multiPrefillTemplate))
      defer {
        s.release.resolve(0)
        conversation.close()
      }

      let owner = conversation.nativeHandle
      let done = try s.start(until: s.arrival) {
        try owner.beginExclusiveTurn()
        defer { owner.endTurn() }
        try owner.withHandle { _ in
          _ = s.hold("active native turn")
        }
      }

      _ = try s.wait(s.arrival, "native turn holding callLock")

      try await self.expectError(.conversation(.turnInProgress)) {
        _ = try await conversation.sendMessage(Message("Concurrent"), hasPendingMessage: true)
      }
      try await self.expectError(.conversation(.turnInProgress)) {
        _ = try await conversation.sendMessage(Message("Concurrent"))
      }
      try await self.expectError(.conversation(.turnInProgress)) {
        for try await _ in conversation.sendMessageStream(
          Message("Concurrent"), hasPendingMessage: true)
        {}
      }
      try await self.expectError(.conversation(.turnInProgress)) {
        for try await _ in conversation.sendMessageStream(Message("Concurrent")) {}
      }

      s.release.resolve()
      _ = try s.wait(done, "native turn completed")

      let appended = try await conversation.sendMessage(
        Message("After native turn"), hasPendingMessage: true)
      try self.require(
        appended.finishReason == "appended",
        "Expected finishReason == appended after native turn.")
      try self.require(
        try conversation.getTokenCount() > 0,
        "Expected sendMessage(hasPendingMessage: true) after turn to increase token count.")
    }
  }

  func testHasPendingMessageWithNonSingleTurnTemplateThrows() async throws {
    let fullHistoryTemplate = """
      {%- for message in messages -%}
        {{- message.content[0].text -}}
      {%- endfor -%}
      """
    let config = ConversationConfig(chatTemplate: fullHistoryTemplate)
    let conversation = try await self.engine.createConversation(with: config)

    do {
      _ = try await conversation.sendMessage(Message("Hello"), hasPendingMessage: true)
      XCTFail("Expected sendMessage(hasPendingMessage: true) to throw without single-turn support.")
    } catch LiteRTLMError.conversation(.invalidResponse(let details)) {
      XCTAssertTrue(details.contains("has_pending_message"), details)
      XCTAssertEqual(
        LiteRTLMError.conversation(.invalidResponse(details)).statusCode, .invalidArgument)
    }

    do {
      for try await _ in conversation.sendMessageStream(Message("Hello"), hasPendingMessage: true) {
        XCTFail("Expected no chunks for a template without single-turn support.")
      }
      XCTFail(
        "Expected sendMessageStream(hasPendingMessage: true) to throw without single-turn support.")
    } catch LiteRTLMError.conversation(.failedToStartStream(let status, let message)) {
      XCTAssertTrue(message.contains("has_pending_message"), message)
      XCTAssertEqual(
        LiteRTLMError.conversation(.failedToStartStream(status: status, message: message))
          .statusCode,
        .invalidArgument)
    }
  }

  func testHasPendingMessageAfterCloseThrows() async throws {
    let conversation = try await createEmbeddedMultiPrefillConversation()
    conversation.close()

    try await expectError(.conversation(.notAlive)) {
      _ = try await conversation.sendMessage(Message("Hello"), hasPendingMessage: true)
    }
    try await expectError(.conversation(.notAlive)) {
      for try await _ in conversation.sendMessageStream(Message("Hello"), hasPendingMessage: true) {
        XCTFail("Expected no chunks after conversation is closed.")
      }
    }
  }
}

struct WeatherOpenApiTool: OpenApiTool {
  let description = """
    {"name": "get_weather", "description": "Get the weather for a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}
    """

  func getToolDescriptionJsonString() -> String { description }

  func execute(paramsJsonString: String) async throws -> String { #"{"weather": "sunny"}"# }
}

struct TimeTool: Tool {
  static let name = "get_time"
  static let description = "Get the current time."

  func run() async throws -> Any { "12:00" }
}
