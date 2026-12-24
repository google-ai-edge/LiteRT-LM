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
import CLiteRTLM

/// The canonical status codes of LiteRT-LM errors.
///
/// The codes and their raw values are those of the native `LiteRtLmStatusCode` (and of
/// `absl::StatusCode`), so every LiteRT-LM binding reports a failure with the same code.
public enum LiteRTLMStatusCode: Int, CaseIterable, Sendable {
  case ok = 0
  case cancelled = 1
  case unknown = 2
  case invalidArgument = 3
  case deadlineExceeded = 4
  case notFound = 5
  case alreadyExists = 6
  case permissionDenied = 7
  case resourceExhausted = 8
  case failedPrecondition = 9
  case aborted = 10
  case outOfRange = 11
  case unimplemented = 12
  case `internal` = 13
  case unavailable = 14
  case dataLoss = 15
  case unauthenticated = 16

  /// Creates the code of the native status `status`, or `.unknown` if the code isn't known.
  init(_ status: LiteRtLmStatusCode) {
    self = LiteRTLMStatusCode(rawValue: Int(status.rawValue)) ?? .unknown
  }
}

/// Errors thrown by the LiteRT-LM Swift API.
///
/// ## Status codes
///
/// `statusCode` tells why an operation failed, with the same `LiteRTLMStatusCode` as the other
/// LiteRT-LM bindings:
///
/// - A native failure, of a blocking call or of a stream, has the code of the native status.
/// - Using a closed or cancelled `Session` or `Conversation`, or starting an operation while a
///   `Session` stream or `Conversation` turn is in progress: `.failedPrecondition`.
/// - An invalid argument or configuration value detected by the Swift API, e.g. empty session
///   inputs: `.invalidArgument`.
/// - Exceeding the recurring tool call limit: `.resourceExhausted`.
///
/// Errors that don't come from a LiteRT-LM status, e.g. failing to parse JSON or a failing tool,
/// have no code (`nil`).
///
/// ## Cancellation
///
/// An operation cancelled by the app with `cancel()` or `close()` throws an error with code
/// `.cancelled`: `.session(.cancelled)` for a `Session` stream or blocking operation, and
/// `.conversation(.cancelled)` for a `Conversation` turn. A stream that its consumer stops, e.g. by
/// breaking out of its `for try await` loop or cancelling its task, just ends, without an error.
public enum LiteRTLMError: Error, LocalizedError, Equatable {
  case engine(EngineError)
  case embeddingEngine(EmbeddingEngineError)
  case conversation(ConversationError)
  case session(SessionError)
  case config(ConfigError)
  case tool(ToolError)
  case message(MessageError)
  case modelInfo(ModelInfoError)
  case modelSync(ModelSyncError)

  public var errorDescription: String? {
    switch self {
    case .engine(let error): return error.errorDescription
    case .embeddingEngine(let error): return error.errorDescription
    case .conversation(let error): return error.errorDescription
    case .session(let error): return error.errorDescription
    case .config(let error): return error.errorDescription
    case .tool(let error): return error.errorDescription
    case .message(let error): return error.errorDescription
    case .modelInfo(let error): return error.errorDescription
    case .modelSync(let error): return error.errorDescription
    }
  }

  /// The status code of the error, or `nil` if the error doesn't come from a LiteRT-LM status, e.g.
  /// failing to parse JSON or a failing tool. See "Status codes" above.
  public var statusCode: LiteRTLMStatusCode? {
    switch self {
    case .engine(let error): return error.statusCode
    case .embeddingEngine(let error): return error.statusCode
    case .conversation(let error): return error.statusCode
    case .session(let error): return error.statusCode
    case .config: return .invalidArgument
    case .tool, .message: return nil
    case .modelInfo(let error): return error.statusCode
    case .modelSync(let error): return error.statusCode
    }
  }

  // MARK: - Native Error Management APIs

  /// Returns the last error message recorded by the native LiteRT-LM C API on the calling thread,
  /// or `nil` if no error has occurred or the error state has been cleared.
  ///
  /// - Note: The native C API uses thread-local storage. When calling `async` Swift methods,
  ///   the operation may suspend and resume on a different thread. To inspect errors across
  ///   `async` operations, prefer inspecting the thrown `LiteRTLMError`, which captures the native
  ///   error message immediately on the invoking thread.
  public static func getLastErrorMessage() -> String? {
    guard let cString = litert_lm_get_last_error_message() else {
      return nil
    }
    return String(cString: cString)
  }

  /// Clears the last error recorded by the native LiteRT-LM C API on the calling thread,
  /// resetting the error message to `nil`.
  public static func clearLastError() {
    litert_lm_clear_last_error()
  }

  /// Retrieves the last error message recorded on the calling thread and clears the thread-local
  /// error state. Returns `nil` if no error has occurred or if the recorded message is empty.
  internal static func consumeLastError() -> String? {
    defer { litert_lm_clear_last_error() }
    guard let cString = litert_lm_get_last_error_message() else {
      return nil
    }
    let message = String(cString: cString)
    return message.isEmpty ? nil : message
  }

  /// Checks the `LiteRtLmStatusCode` returned by the native C API function `functionName`.
  ///
  /// Must be called on the thread that made the native call, immediately after it, because the
  /// native error message is stored in thread-local storage.
  ///
  /// - Parameters:
  ///   - status: The status code returned by the native call.
  ///   - functionName: The name of the native function, used in the error details.
  ///   - makeError: Builds the error to throw from a description of the failure.
  /// - Throws: The error built by `makeError` if `status` is not `kLiteRtLmStatusOk`. Its details
  ///   contain `functionName`, the status code and the native last error message.
  static func check(
    _ status: LiteRtLmStatusCode, _ functionName: String, _ makeError: (String) -> LiteRTLMError
  ) throws {
    guard status == kLiteRtLmStatusOk else {
      throw makeError(failureDetails(status, functionName))
    }
  }

  /// Returns the details of the failure of the native C API function `functionName` with the status
  /// `status`, and clears the native last error message, which the details contain.
  ///
  /// Must be called on the thread that made the native call, immediately after it, because the
  /// native error message is stored in thread-local storage.
  ///
  /// The details contain the raw value of `status`, even if `LiteRTLMStatusCode` doesn't know it.
  static func failureDetails(_ status: LiteRtLmStatusCode, _ functionName: String) -> String {
    let message = consumeLastError() ?? "no error message available"
    return failureDetails(functionName, Int(status.rawValue), message)
  }

  /// Returns the details of the failure of the native C API function `functionName` with the status
  /// code `code` and the native error message `message`.
  ///
  /// `statusCode(ofDetails:)` reads `code` back from them, which is how the errors whose cases only
  /// carry details report their status code.
  static func failureDetails(
    _ functionName: String, _ code: LiteRTLMStatusCode, _ message: String
  ) -> String {
    return failureDetails(functionName, code.rawValue, message)
  }

  /// Returns the details of a native C API function `functionName` that succeeded but returned a
  /// null `output`, e.g. "string", which breaks its contract: an `.internal` failure.
  static func nullOutputDetails(_ functionName: String, _ output: String) -> String {
    return failureDetails(functionName, .internal, "returned a null \(output)")
  }

  private static func failureDetails(
    _ functionName: String, _ rawStatus: Int, _ message: String
  ) -> String {
    return "\(functionName)\(failureInfix)\(rawStatus): \(message)"
  }

  private static let failureInfix = " failed with status "
  private static let nativeFunctionPrefix = "litert_lm_"

  /// Returns the status code of the details of a native failure made by `failureDetails` or
  /// `nullOutputDetails`, or `nil` for other details. Unknown raw status values are `.unknown`.
  static func statusCode(ofDetails details: String) -> LiteRTLMStatusCode? {
    guard let infix = details.range(of: failureInfix),
      isNativeFunctionName(details[..<infix.lowerBound])
    else {
      return nil
    }
    let rest = details[infix.upperBound...]
    guard let colon = rest.firstIndex(of: ":"), let rawValue = Int(rest[..<colon]) else {
      return nil
    }
    return LiteRTLMStatusCode(rawValue: rawValue) ?? .unknown
  }

  /// Whether `name` is the name of a LiteRT-LM C API function, e.g. "litert_lm_engine_create".
  private static func isNativeFunctionName(_ name: Substring) -> Bool {
    return name.hasPrefix(nativeFunctionPrefix) && name.count > nativeFunctionPrefix.count
      && name.allSatisfy { $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "_") }
  }

  /// Returns the status code of the native stream chunk `chunk`, which carries an error, or
  /// `.unknown` if it can't be read or is `.ok`.
  static func statusCode(ofChunk chunk: OpaquePointer?) -> LiteRTLMStatusCode {
    var status = kLiteRtLmStatusUnknown
    guard litert_lm_stream_chunk_get_status_code(chunk, &status) == kLiteRtLmStatusOk else {
      clearLastError()
      return .unknown
    }
    let code = LiteRTLMStatusCode(status)
    return code == .ok ? .unknown : code
  }

  /// Calls a native constructor that returns a status code and writes the new handle to an
  /// out-parameter, and returns the handle.
  ///
  /// `body` must make the native call synchronously on the calling thread, passing its argument
  /// as the out-parameter.
  ///
  /// - Parameters:
  ///   - functionName: The name of the native function, used in the error details.
  ///   - makeError: Builds the error to throw from a description of the failure.
  ///   - body: Calls the native constructor with the given out-parameter and returns its status.
  /// - Returns: The created handle, owned by the caller.
  /// - Throws: The error built by `makeError` if the call fails or produces no handle.
  static func create(
    _ functionName: String, _ makeError: (String) -> LiteRTLMError,
    _ body: (UnsafeMutablePointer<OpaquePointer?>) -> LiteRtLmStatusCode
  ) throws -> OpaquePointer {
    var handle: OpaquePointer?
    try check(body(&handle), functionName, makeError)
    guard let handle else {
      throw makeError(nullOutputDetails(functionName, "handle"))
    }
    return handle
  }

  /// Calls a native accessor that returns a status code and writes its result to an
  /// out-parameter, and returns the result.
  ///
  /// `body` must make the native call synchronously on the calling thread, passing its argument
  /// as the out-parameter.
  ///
  /// - Parameters:
  ///   - initialValue: The value the out-parameter holds before the call.
  ///   - functionName: The name of the native function, used in the error details.
  ///   - makeError: Builds the error to throw from a description of the failure.
  ///   - body: Calls the native accessor with the given out-parameter and returns its status.
  /// - Returns: The value written to the out-parameter.
  /// - Throws: The error built by `makeError` if the call fails.
  static func get<T>(
    _ initialValue: T, _ functionName: String, _ makeError: (String) -> LiteRTLMError,
    _ body: (UnsafeMutablePointer<T>) -> LiteRtLmStatusCode
  ) throws -> T {
    var value = initialValue
    try check(body(&value), functionName, makeError)
    return value
  }

  /// Specific errors related to the `Engine`.
  public enum EngineError: Error, LocalizedError, Equatable {
    case alreadyInitialized
    case failedToCreateSettings(String)
    case failedToCreateEngine(String)
    case notInitialized
    case failedToCreateSessionConfig(String)
    case failedToCreateConversationConfig(String)
    case failedToCreateConversation(String)
    case failedToCreateSession(String)
    case failedToSetLoraPath(String)
    case failedToSetAudioLoraPath(String)
    case failedToSetSupportedLoraRanks(String)
    case failedToSetSupportedAudioLoraRanks(String)
    case notOptedIntoExperimentalAPIs
    case failedToUpdateGPUEnableMetalResidencySet(String)

    public static let failedToCreateSettings = EngineError.failedToCreateSettings("")
    public static let failedToCreateEngine = EngineError.failedToCreateEngine("")
    public static let failedToCreateSessionConfig = EngineError.failedToCreateSessionConfig("")
    public static let failedToCreateConversationConfig =
      EngineError.failedToCreateConversationConfig("")
    public static let failedToCreateConversation = EngineError.failedToCreateConversation("")
    public static let failedToCreateSession = EngineError.failedToCreateSession("")
    public static let failedToSetLoraPath = EngineError.failedToSetLoraPath("")
    public static let failedToSetAudioLoraPath = EngineError.failedToSetAudioLoraPath("")
    public static let failedToSetSupportedLoraRanks = EngineError.failedToSetSupportedLoraRanks("")
    public static let failedToSetSupportedAudioLoraRanks =
      EngineError.failedToSetSupportedAudioLoraRanks("")
    public static let failedToUpdateGPUEnableMetalResidencySet =
      EngineError.failedToUpdateGPUEnableMetalResidencySet("")

    public var errorDescription: String? {
      switch self {
      case .alreadyInitialized:
        return "Engine is already initialized."
      case .failedToCreateSettings(let details):
        return details.isEmpty
          ? "Failed to create engine settings."
          : "Failed to create engine settings: \(details)"
      case .failedToCreateEngine(let details):
        return details.isEmpty
          ? "Failed to create engine."
          : "Failed to create engine: \(details)"
      case .notInitialized:
        return "Engine is not initialized."
      case .failedToCreateSessionConfig(let details):
        return details.isEmpty
          ? "Failed to create session config."
          : "Failed to create session config: \(details)"
      case .failedToCreateConversationConfig(let details):
        return details.isEmpty
          ? "Failed to create conversation config."
          : "Failed to create conversation config: \(details)"
      case .failedToCreateConversation(let details):
        return details.isEmpty
          ? "Failed to create conversation."
          : "Failed to create conversation: \(details)"
      case .failedToCreateSession(let details):
        return details.isEmpty
          ? "Failed to create session."
          : "Failed to create session: \(details)"
      case .failedToSetLoraPath(let details):
        return details.isEmpty
          ? "Failed to set LoRA path."
          : "Failed to set LoRA path: \(details)"
      case .failedToSetAudioLoraPath(let details):
        return details.isEmpty
          ? "Failed to set Audio LoRA path."
          : "Failed to set Audio LoRA path: \(details)"
      case .failedToSetSupportedLoraRanks(let details):
        return details.isEmpty
          ? "Failed to set supported LoRA ranks."
          : "Failed to set supported LoRA ranks: \(details)"
      case .failedToSetSupportedAudioLoraRanks(let details):
        return details.isEmpty
          ? "Failed to set supported Audio LoRA ranks."
          : "Failed to set supported Audio LoRA ranks: \(details)"
      case .notOptedIntoExperimentalAPIs:
        return """
          Must opt into experimental APIs by calling `ExperimentalFlags.optIntoExperimentalAPIs()` \
          before calling this method.
          """
      case .failedToUpdateGPUEnableMetalResidencySet(let details):
        return details.isEmpty
          ? "Failed to update GPU enable Metal residency set."
          : "Failed to update GPU enable Metal residency set: \(details)"
      }
    }

    /// The status code of the error. See `LiteRTLMError.statusCode`.
    var statusCode: LiteRTLMStatusCode? {
      switch self {
      case .alreadyInitialized, .notInitialized, .notOptedIntoExperimentalAPIs:
        return .failedPrecondition
      case .failedToCreateSettings(let details), .failedToCreateEngine(let details),
        .failedToCreateSessionConfig(let details), .failedToCreateConversationConfig(let details),
        .failedToCreateConversation(let details), .failedToCreateSession(let details),
        .failedToSetLoraPath(let details), .failedToSetAudioLoraPath(let details),
        .failedToSetSupportedLoraRanks(let details),
        .failedToSetSupportedAudioLoraRanks(let details),
        .failedToUpdateGPUEnableMetalResidencySet(let details):
        return LiteRTLMError.statusCode(ofDetails: details)
      }
    }

    /// Equality comparison for `EngineError`.
    ///
    /// - Note: For backwards compatibility with legacy static error constants (which have empty
    ///   detail strings), two errors of the same case compare equal if their messages match or if
    ///   either message is empty.
    public static func == (lhs: EngineError, rhs: EngineError) -> Bool {
      switch (lhs, rhs) {
      case (.alreadyInitialized, .alreadyInitialized),
        (.notInitialized, .notInitialized),
        (.notOptedIntoExperimentalAPIs, .notOptedIntoExperimentalAPIs):
        return true
      case (.failedToCreateSettings(let a), .failedToCreateSettings(let b)),
        (.failedToCreateEngine(let a), .failedToCreateEngine(let b)),
        (.failedToCreateSessionConfig(let a), .failedToCreateSessionConfig(let b)),
        (.failedToCreateConversationConfig(let a), .failedToCreateConversationConfig(let b)),
        (.failedToCreateConversation(let a), .failedToCreateConversation(let b)),
        (.failedToCreateSession(let a), .failedToCreateSession(let b)),
        (.failedToSetLoraPath(let a), .failedToSetLoraPath(let b)),
        (.failedToSetAudioLoraPath(let a), .failedToSetAudioLoraPath(let b)),
        (.failedToSetSupportedLoraRanks(let a), .failedToSetSupportedLoraRanks(let b)),
        (.failedToSetSupportedAudioLoraRanks(let a), .failedToSetSupportedAudioLoraRanks(let b)),
        (
          .failedToUpdateGPUEnableMetalResidencySet(let a),
          .failedToUpdateGPUEnableMetalResidencySet(let b)
        ):
        return a == b || a.isEmpty || b.isEmpty
      default:
        return false
      }
    }
  }

  /// Specific errors related to the `EmbeddingEngine`.
  public enum EmbeddingEngineError: Error, LocalizedError, Equatable {
    case alreadyInitialized
    case failedToCreateSettings(String)
    case failedToCreateEngine(String)
    case notInitialized
    case failedToCreateInputData(String)
    case failedToComputeEmbedding(String)
    case failedToComputeEmbeddingBatch(String)

    public static let failedToCreateSettings = EmbeddingEngineError.failedToCreateSettings("")
    public static let failedToCreateEngine = EmbeddingEngineError.failedToCreateEngine("")
    public static let failedToCreateInputData = EmbeddingEngineError.failedToCreateInputData("")
    public static let failedToComputeEmbedding = EmbeddingEngineError.failedToComputeEmbedding("")
    public static let failedToComputeEmbeddingBatch =
      EmbeddingEngineError.failedToComputeEmbeddingBatch("")

    public var errorDescription: String? {
      switch self {
      case .alreadyInitialized:
        return "EmbeddingEngine is already initialized."
      case .failedToCreateSettings(let details):
        return details.isEmpty
          ? "Failed to create embedding engine settings."
          : "Failed to create embedding engine settings: \(details)"
      case .failedToCreateEngine(let details):
        return details.isEmpty
          ? "Failed to create embedding engine."
          : "Failed to create embedding engine: \(details)"
      case .notInitialized:
        return "EmbeddingEngine is not initialized."
      case .failedToCreateInputData(let details):
        return details.isEmpty
          ? "Failed to create input data for embedding."
          : "Failed to create input data for embedding: \(details)"
      case .failedToComputeEmbedding(let details):
        return details.isEmpty
          ? "Failed to compute embedding."
          : "Failed to compute embedding: \(details)"
      case .failedToComputeEmbeddingBatch(let details):
        return details.isEmpty
          ? "Failed to compute embedding batch."
          : "Failed to compute embedding batch: \(details)"
      }
    }

    /// The status code of the error. See `LiteRTLMError.statusCode`.
    var statusCode: LiteRTLMStatusCode? {
      switch self {
      case .alreadyInitialized, .notInitialized:
        return .failedPrecondition
      case .failedToCreateSettings(let details), .failedToCreateEngine(let details),
        .failedToCreateInputData(let details), .failedToComputeEmbedding(let details),
        .failedToComputeEmbeddingBatch(let details):
        return LiteRTLMError.statusCode(ofDetails: details)
      }
    }

    /// Equality comparison for `EmbeddingEngineError`.
    ///
    /// - Note: For backwards compatibility with legacy static error constants (which have empty
    ///   detail strings), two errors of the same case compare equal if their messages match or if
    ///   either message is empty.
    public static func == (lhs: EmbeddingEngineError, rhs: EmbeddingEngineError) -> Bool {
      switch (lhs, rhs) {
      case (.alreadyInitialized, .alreadyInitialized),
        (.notInitialized, .notInitialized):
        return true
      case (.failedToCreateSettings(let a), .failedToCreateSettings(let b)),
        (.failedToCreateEngine(let a), .failedToCreateEngine(let b)),
        (.failedToCreateInputData(let a), .failedToCreateInputData(let b)),
        (.failedToComputeEmbedding(let a), .failedToComputeEmbedding(let b)),
        (.failedToComputeEmbeddingBatch(let a), .failedToComputeEmbeddingBatch(let b)):
        return a == b || a.isEmpty || b.isEmpty
      default:
        return false
      }
    }
  }

  /// Specific errors related to `Conversation`.
  public enum ConversationError: Error, LocalizedError, Equatable {
    case notAlive
    /// Another turn (`sendMessage` or `sendMessageStream`) is already in progress on this
    /// conversation. Wait until it finishes before starting another turn.
    case turnInProgress
    case failedToSerializeMessage
    case invalidResponse(String)
    case recurringToolCallLimitExceeded(limit: Int)
    case failedToStartStream(status: Int, message: String)
    case invalidJson(String)
    case toolExecutionError(name: String, error: String)
    case benchmarkNotEnabled
    case benchmarkInfoUnavailable
    case responseFormatNotEnabled
    /// The turn was cancelled with `Conversation.cancel()` or `Conversation.close()`.
    case cancelled

    public static func failedToStartStream(status: Int) -> ConversationError {
      .failedToStartStream(status: status, message: "")
    }

    public var errorDescription: String? {
      switch self {
      case .notAlive:
        return "Conversation is not alive."
      case .turnInProgress:
        return "Another turn is in progress on the conversation."
      case .failedToSerializeMessage:
        return "Failed to serialize message to JSON string."
      case .invalidResponse(let details):
        return "Invalid response from native layer: \(details)"
      case .recurringToolCallLimitExceeded(let limit):
        return "Exceeded recurring tool call limit of \(limit)"
      case .failedToStartStream(let status, let details):
        return details.isEmpty
          ? "Failed to start stream. Status: \(status)"
          : "Failed to start stream (status \(status)): \(details)"
      case .invalidJson(let details):
        return "Invalid JSON: \(details)"
      case .toolExecutionError(let name, let error):
        return "Error processing tool call \(name): \(error)"
      case .benchmarkNotEnabled:
        return """
          Benchmark flag is not enabled. Please enable the flag by setting setting \
          ExperimentalFlags.enableBenchmark to true before initializing the Engine.
          """
      case .benchmarkInfoUnavailable:
        return "Failed to get benchmark info."
      case .responseFormatNotEnabled:
        return
          "responseFormat cannot be used unless enableResponseFormat=true was passed to ConversationConfig."
      case .cancelled:
        return "The conversation operation was cancelled."
      }
    }

    /// The status code of the error. See `LiteRTLMError.statusCode`.
    var statusCode: LiteRTLMStatusCode? {
      switch self {
      case .notAlive, .turnInProgress, .benchmarkNotEnabled, .responseFormatNotEnabled:
        return .failedPrecondition
      case .invalidResponse(let details):
        return LiteRTLMError.statusCode(ofDetails: details)
      case .recurringToolCallLimitExceeded:
        return .resourceExhausted
      case .failedToStartStream(let status, _):
        return LiteRTLMStatusCode(rawValue: status) ?? .unknown
      case .cancelled:
        return .cancelled
      case .failedToSerializeMessage, .invalidJson, .toolExecutionError, .benchmarkInfoUnavailable:
        return nil
      }
    }

    /// Equality comparison for `ConversationError`.
    ///
    /// - Note: For backwards compatibility with legacy `failedToStartStream(status:)` without a
    ///   message, errors match if statuses are equal and messages match or either is empty.
    public static func == (lhs: ConversationError, rhs: ConversationError) -> Bool {
      switch (lhs, rhs) {
      case (.notAlive, .notAlive),
        (.turnInProgress, .turnInProgress),
        (.failedToSerializeMessage, .failedToSerializeMessage),
        (.benchmarkNotEnabled, .benchmarkNotEnabled),
        (.benchmarkInfoUnavailable, .benchmarkInfoUnavailable),
        (.responseFormatNotEnabled, .responseFormatNotEnabled),
        (.cancelled, .cancelled):
        return true
      case (.invalidResponse(let a), .invalidResponse(let b)),
        (.invalidJson(let a), .invalidJson(let b)):
        return a == b
      case (.recurringToolCallLimitExceeded(let a), .recurringToolCallLimitExceeded(let b)):
        return a == b
      case (.failedToStartStream(let s1, let m1), .failedToStartStream(let s2, let m2)):
        return s1 == s2 && (m1 == m2 || m1.isEmpty || m2.isEmpty)
      case (.toolExecutionError(let n1, let e1), .toolExecutionError(let n2, let e2)):
        return n1 == n2 && e1 == e2
      default:
        return false
      }
    }
  }

  /// Specific errors related to `Session`.
  public enum SessionError: Error, LocalizedError, Equatable {
    /// The session was closed with `Session.close()`, or cancelled with `Session.cancel()` or by
    /// terminating one of its streams early, and can't be used anymore.
    case notAlive
    /// A stream started by `Session.runDecodeStream()` or `Session.generateContentStream(_:)` is
    /// still running. Wait until it finishes before starting another operation.
    case streamInProgress
    /// The input passed to the session is invalid, e.g. an empty input list, which the native
    /// session rejects, or input data that couldn't be created.
    case invalidInput(String)
    /// A native session operation failed.
    case operationFailed(String)
    /// A stream couldn't be started.
    case failedToStartStream(status: Int, message: String)
    /// A stream that has started failed.
    case streamFailed(String)
    /// An operation, i.e. a stream or a blocking operation, was cancelled with `Session.cancel()`
    /// or `Session.close()`.
    case cancelled
    /// `Session.getBenchmarkInfo()` was called without enabling
    /// `ExperimentalFlags.enableBenchmark` before initializing the engine.
    case benchmarkNotEnabled
    /// The benchmark info couldn't be read.
    case benchmarkInfoUnavailable

    public var errorDescription: String? {
      switch self {
      case .notAlive:
        return "Session is not alive."
      case .streamInProgress:
        return "A stream is in progress on the session."
      case .invalidInput(let details):
        return "Invalid session input: \(details)"
      case .operationFailed(let details):
        return "Session operation failed: \(details)"
      case .failedToStartStream(let status, let details):
        return "Failed to start stream (status \(status)): \(details)"
      case .streamFailed(let details):
        return "Stream failed: \(details)"
      case .cancelled:
        return "The session operation was cancelled."
      case .benchmarkNotEnabled:
        return """
          Benchmark flag is not enabled. Please enable the flag by setting \
          ExperimentalFlags.enableBenchmark to true before initializing the Engine.
          """
      case .benchmarkInfoUnavailable:
        return "Failed to get benchmark info."
      }
    }

    /// The status code of the error. See `LiteRTLMError.statusCode`.
    var statusCode: LiteRTLMStatusCode? {
      switch self {
      case .notAlive, .streamInProgress, .benchmarkNotEnabled:
        return .failedPrecondition
      case .invalidInput(let details):
        return LiteRTLMError.statusCode(ofDetails: details) ?? .invalidArgument
      case .operationFailed(let details), .streamFailed(let details):
        return LiteRTLMError.statusCode(ofDetails: details)
      case .failedToStartStream(let status, _):
        return LiteRTLMStatusCode(rawValue: status) ?? .unknown
      case .cancelled:
        return .cancelled
      case .benchmarkInfoUnavailable:
        return nil
      }
    }
  }

  public enum ConfigError: Error, LocalizedError, Equatable {
    case invalidMaxNumTokens
    case invalidMaxNumImages(count: Int)
    case invalidMaxOutputTokens
    case invalidTopK
    case invalidTopP
    case invalidTemperature
    case multipleSystemMessages
    case invalidJsonSchema(String)

    public var errorDescription: String? {
      switch self {
      case .invalidMaxNumTokens:
        return "maxNumTokens must be positive or nil (use the default from model or engine)."
      case .invalidMaxNumImages:
        return "maxNumImages must be non-negative or nil (use the default from model or engine)."
      case .invalidMaxOutputTokens:
        return "maxOutputTokens must be in 1...Int32.max, or nil (use the runtime default)."
      case .invalidTopK:
        return "topK should be positive."
      case .invalidTopP:
        return "topP not between 0 and 1"
      case .invalidTemperature:
        return "temperature should be non-negative"
      case .multipleSystemMessages:
        return "Cannot set both systemMessage and have system messages in initialMessages."
      case .invalidJsonSchema(let schema):
        return "Invalid JSON schema: \(schema)"
      }
    }
  }

  /// Specific errors related to tools.
  public enum ToolError: Error, LocalizedError, Equatable {
    case notFound(name: String)
    case invalidDescription(String)

    public var errorDescription: String? {
      switch self {
      case .notFound(let name):
        return "Tool '\(name)' not found."
      case .invalidDescription(let details):
        return "Invalid OpenAPI tool description. \(details)"
      }
    }
  }

  /// Specific errors related to messages.
  public enum MessageError: Error, LocalizedError, Equatable {
    case failedToConvertToJson
    case invalidContent

    public var errorDescription: String? {
      switch self {
      case .failedToConvertToJson:
        return "Failed to convert Message to JSON string."
      case .invalidContent:
        return "No content found in JSON string. Cannot create Message."
      }
    }
  }

  /// Specific errors related to `ModelInfo`.
  public enum ModelInfoError: Error, LocalizedError, Equatable {
    case failedToLoadModel(String)

    public static let failedToLoadModel = ModelInfoError.failedToLoadModel("")
    public static let failedToCreateModelInfo = ModelInfoError.failedToLoadModel("")
    public static func failedToCreateModelInfo(_ details: String) -> ModelInfoError {
      .failedToLoadModel(details)
    }

    public var errorDescription: String? {
      switch self {
      case .failedToLoadModel(let details):
        return details.isEmpty
          ? "Failed to load model file."
          : "Failed to load model file: \(details)"
      }
    }

    /// The status code of the error. See `LiteRTLMError.statusCode`.
    var statusCode: LiteRTLMStatusCode? {
      switch self {
      case .failedToLoadModel(let details):
        return LiteRTLMError.statusCode(ofDetails: details)
      }
    }

    /// Equality comparison for `ModelInfoError`.
    public static func == (lhs: ModelInfoError, rhs: ModelInfoError) -> Bool {
      switch (lhs, rhs) {
      case (.failedToLoadModel(let a), .failedToLoadModel(let b)):
        return a == b || a.isEmpty || b.isEmpty
      }
    }
  }

  /// Specific errors related to `ModelSync`.
  public enum ModelSyncError: Error, LocalizedError, Equatable, Sendable {
    case failedToCreateOptions(String)
    case failedToPlanSync(String)
    case failedToUpdateModel(String)
    case failedToCacheSync(String)
    case invalidURL(String)
    case invalidRange(String)
    case invalidArgument(String)
    case httpStatusError(statusCode: Int, message: String)
    case rangeHeaderIgnored(String)

    public var errorDescription: String? {
      switch self {
      case .failedToCreateOptions(let details):
        return details.isEmpty
          ? "Failed to create model sync options."
          : "Failed to create model sync options: \(details)"
      case .failedToPlanSync(let details):
        return details.isEmpty
          ? "Failed to compute model sync plan."
          : "Failed to compute model sync plan: \(details)"
      case .failedToUpdateModel(let details):
        return details.isEmpty
          ? "Failed to update model."
          : "Failed to update model: \(details)"
      case .failedToCacheSync(let details):
        return details.isEmpty
          ? "Failed to sync cached model."
          : "Failed to sync cached model: \(details)"
      case .invalidURL(let details):
        return "Invalid URL: \(details)"
      case .invalidRange(let details):
        return "Invalid range: \(details)"
      case .invalidArgument(let details):
        return "Invalid argument: \(details)"
      case .httpStatusError(let statusCode, let message):
        return message.isEmpty
          ? "HTTP \(statusCode)"
          : "HTTP \(statusCode): \(message)"
      case .rangeHeaderIgnored(let details):
        return "Server ignored Range header: \(details)"
      }
    }

    /// The status code of the error. See `LiteRTLMError.statusCode`.
    var statusCode: LiteRTLMStatusCode? {
      switch self {
      case .failedToCreateOptions(let details), .failedToPlanSync(let details),
        .failedToUpdateModel(let details), .failedToCacheSync(let details):
        return LiteRTLMError.statusCode(ofDetails: details)
      case .invalidURL, .invalidRange, .invalidArgument:
        return .invalidArgument
      case .httpStatusError, .rangeHeaderIgnored:
        return nil
      }
    }
  }
}
