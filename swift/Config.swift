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

/// The backend to use for the LiteRT-LM engine.
///
/// Swift version of the C++'s `litert::lm::Backend`.
public enum Backend: Equatable, Hashable, Sendable {
  /// CPU LiteRT backend.
  case cpu(threadCount: Int? = nil)
  /// GPU LiteRT backend.
  case gpu

  public var rawValue: String {
    switch self {
    case .cpu: return "cpu"
    case .gpu: return "gpu"
    }
  }

  public init?(rawValue: String) {
    switch rawValue {
    case "cpu": self = .cpu()
    case "gpu": self = .gpu
    default: return nil
    }
  }
}

/// Activation data type for inference.
///
/// Note: Support depends on the specific model architecture and target backend. Most models
/// support `.float16` and `.float32` (when not overriding, GPU backends typically default to
/// `.float16` to optimize throughput, while CPU backends typically default to `.float32`).
/// Setting an activation data type not supported by the model or backend (e.g., `.int8` on a
/// standard float model) will cause `Engine.initialize()` to fail with an error (e.g. tensor
/// type mismatch or unsupported sampler).
public enum ActivationDataType: Int32, Equatable, Hashable, Sendable {
  /// 32-bit floating point activation data type.
  case float32 = 0
  /// 16-bit floating point activation data type.
  case float16 = 1
  /// 16-bit integer activation data type.
  case int16 = 2
  /// 8-bit integer activation data type.
  case int8 = 3
}

/// Configuration for the LiteRT-LM engine.
public struct EngineConfig: Hashable, Sendable {
  /// The file path to the LiteRT-LM model.
  public let modelPath: String
  /// The backend to use for the engine. If `nil`, the engine chooses its default backend: CPU on
  /// iOS and macOS. Use `ModelInfo.supportedBackends(for:)` to see the backends a model supports.
  public let backend: Backend?
  /// The backend to use for the vision executor. If `nil`, vision executor will
  /// not be initialized.
  public let visionBackend: Backend?
  /// The backend to use for the audio executor. If `nil`, audio executor will
  /// not be initialized.
  public let audioBackend: Backend?
  /// The maximum number of the sum of input and output tokens. It is equivalent
  /// to the size of the kv-cache. When `nil`, use the default value from the model or the engine.
  public let maxNumTokens: Int?
  /// The directory for placing cache files. It should be a directory where the
  /// application has write access. If `nil`, it uses the directory of the `modelPath`.
  public let cacheDir: String?
  /// The rank of the text LoRA weights. If 0 or nil, LoRA is disabled.
  public let loraRank: Int?
  /// The rank of the audio LoRA weights. If 0 or nil, audio LoRA is disabled.
  public let audioLoraRank: Int?
  /// Optional activation data type override for inference (e.g., `.float32`, `.float16`).
  /// When `nil`, use the default value from the model or the engine (typically `.float16` for
  /// GPU backends to optimize throughput and memory bandwidth, and `.float32` for CPU backends).
  /// Note: If the specified activation data type is not supported by the model or backend,
  /// `Engine.initialize()` will fail with an error at initialization time.
  public let activationDataType: ActivationDataType?
  /// The default speculative decoding (e.g. MTP) configuration of the engine's conversations; each
  /// conversation can override any field with `ConversationConfig.speculativeDecodingConfig`.
  /// Fields left `nil` use the runtime defaults (mode `.off`). `.on` and `.adaptive` load the
  /// drafter when the engine is initialized. If set, its mode takes precedence over the deprecated
  /// `ExperimentalFlags.enableSpeculativeDecoding`.
  public let speculativeDecodingConfig: SpeculativeDecodingConfig?

  /// - Parameters:
  ///   - modelPath: The file path to the LiteRT-LM model.
  ///   - backend: The backend to use for the engine. Defaults to `nil`, which lets the engine
  ///     choose: CPU on iOS and macOS.
  ///   - visionBackend: The backend to use for the vision executor. If `nil`, vision executor
  ///     will not be initialized.
  ///   - audioBackend: The backend to use for the audio executor. If `nil`, audio executor will
  ///     not be initialized.
  ///   - maxNumTokens: The maximum number of the sum of input and output tokens. It is
  ///     equivalent to the size of the kv-cache. When `nil`, use the default value from the
  ///     model or the engine.
  ///   - cacheDir: The directory for placing cache files. It should be a directory where the
  ///     application has write access. If `nil`, it uses the directory of the `modelPath`.
  ///   - loraRank: The rank of the text LoRA weights.
  ///   - audioLoraRank: The rank of the audio LoRA weights.
  ///   - activationDataType: Optional activation data type override for inference. When `nil`,
  ///     defaults to the model/engine default (typically `.float16` for GPU and `.float32` for
  ///     CPU). Note: If the specified type is not supported by the model or backend,
  ///     `Engine.initialize()` will fail.
  ///   - speculativeDecodingConfig: The default speculative decoding configuration of the
  ///     engine's conversations. If `nil`, uses the runtime defaults (mode `.off`).
  /// - Throws: `LiteRTLMError` if `maxNumTokens` is less than or equal to 0.
  public init(
    modelPath: String, backend: Backend? = nil, visionBackend: Backend? = nil,
    audioBackend: Backend? = nil,
    maxNumTokens: Int? = nil,
    cacheDir: String? = nil,
    loraRank: Int? = nil,
    audioLoraRank: Int? = nil,
    activationDataType: ActivationDataType? = nil,
    speculativeDecodingConfig: SpeculativeDecodingConfig? = nil
  ) throws {
    if let maxNumTokens, maxNumTokens <= 0 {
      throw LiteRTLMError.config(.invalidMaxNumTokens)
    }
    self.modelPath = modelPath
    self.backend = backend
    self.visionBackend = visionBackend
    self.audioBackend = audioBackend
    self.maxNumTokens = maxNumTokens
    self.cacheDir = cacheDir
    self.loraRank = loraRank
    self.audioLoraRank = audioLoraRank
    self.activationDataType = activationDataType
    self.speculativeDecodingConfig = speculativeDecodingConfig
  }
}

/// Configuration for the sampling process.
///
/// Each property left `nil` keeps the model's default sampler value (from the model metadata); each
/// property that is set overrides only that value. For example,
/// `try SamplerConfig(temperature: 0.8)` samples like the model's default sampler with temperature
/// 0.8, and `try SamplerConfig()` keeps the model's default sampler.
public struct SamplerConfig {

  /// The number of most likely tokens (top logits) to consider at each step of sampling, or `nil`
  /// for the model's default.
  public let topK: Int?

  /// The cumulative probability threshold for nucleus sampling, or `nil` for the model's default.
  public let topP: Float?

  /// The temperature to use for sampling, or `nil` for the model's default.
  public let temperature: Float?

  /// The seed to use for randomization, or `nil` for the model's default.
  public let seed: Int?

  /// - Parameters:
  ///   - topK: The number of most likely tokens (top logits) to consider at each step of sampling,
  ///     or `nil` for the model's default.
  ///   - topP: The cumulative probability threshold for nucleus sampling, or `nil` for the model's
  ///     default.
  ///   - temperature: The temperature to use for sampling, or `nil` for the model's default.
  ///   - seed: The seed to use for randomization, or `nil` for the model's default.
  /// - Throws: `LiteRTLMError` if `topK` is set and less than or equal to 0, `topP` is set and not
  ///   in [0, 1], or `temperature` is set and less than 0.
  public init(
    topK: Int? = nil,
    topP: Float? = nil,
    temperature: Float? = nil,
    seed: Int? = nil
  ) throws {
    if let topK, topK <= 0 || Int32(exactly: topK) == nil {
      throw LiteRTLMError.config(.invalidTopK)
    }
    if let topP, !(topP >= 0 && topP <= 1) {
      throw LiteRTLMError.config(.invalidTopP)
    }
    if let temperature, !(temperature >= 0 && temperature.isFinite) {
      throw LiteRTLMError.config(.invalidTemperature)
    }

    self.topK = topK
    self.topP = topP
    self.temperature = temperature
    self.seed = seed
  }
}

/// Configuration for thinking/reasoning generation.
public struct ThinkingConfig: Equatable {
  /// Whether thinking/reasoning generation is enabled.
  public let enableThinking: Bool
  /// The token budget for thinking/reasoning generation. Defaults to -1 (infinite budget).
  public let thinkingTokenBudget: Int

  /// - Parameters:
  ///   - enableThinking: Whether thinking/reasoning generation is enabled.
  ///   - thinkingTokenBudget: The token budget for thinking/reasoning generation. Defaults to -1
  ///     (infinite budget).
  public init(enableThinking: Bool = true, thinkingTokenBudget: Int = -1) {
    self.enableThinking = enableThinking
    self.thinkingTokenBudget = thinkingTokenBudget
  }
}

/// How speculative decoding (e.g. MTP) is used during decode.
///
/// The modes match the values of the `--speculative_decoding` flag of the LiteRT-LM CLI (`off`,
/// `on` and `adaptive`).
public enum SpeculativeDecodingMode: Int32, Equatable, Hashable, Sendable {
  /// Never speculate.
  case off = 0
  /// Speculate on every decode step.
  case on = 1
  /// Speculate only while it is measured to be faster than plain decoding. Backends that do not
  /// support adaptive speculation speculate on every decode step, like `.on`.
  case adaptive = 2

  /// The corresponding C API value.
  var cValue: LiteRtLmSpeculativeDecodingMode {
    switch self {
    case .off: return kLiteRtLmSpeculativeDecodingModeOff
    case .on: return kLiteRtLmSpeculativeDecodingModeOn
    case .adaptive: return kLiteRtLmSpeculativeDecodingModeAdaptive
    }
  }
}

/// Speculative decoding (e.g. MTP) configuration.
///
/// Set on `EngineConfig` as the default of the engine's conversations, and on
/// `ConversationConfig` as an override. Fields left `nil` inherit the engine's values (on the
/// engine: the runtime defaults).
public struct SpeculativeDecodingConfig: Equatable, Hashable, Sendable {
  /// How speculative decoding is used. The runtime default is `.off`.
  public var mode: SpeculativeDecodingMode?

  /// The lenience factor c in [0, 1] of the speculative decoding acceptance test.
  ///
  /// - Warning: Any c > 0 gives up the quality guarantee of speculative decoding. With c = 0 (the
  ///   runtime default), speculative decoding is lossless: emitted tokens follow the sampling
  ///   distribution p, the same as without speculative decoding. With c > 0, a drafted token that
  ///   differs from the verifier's sample is still accepted with probability c, so emitted tokens
  ///   follow (1 - c) * p + c * delta(draft) and can differ from what the model itself would
  ///   produce. Only set c > 0 if lower output quality is an acceptable price for speed; c = 1
  ///   accepts every drafted token.
  ///
  /// The NPU backend does not support lenience and stays exact. Values outside [0, 1] are rejected
  /// when the config is applied (engine initialization or conversation creation).
  public var lenience: Float?

  /// - Parameters:
  ///   - mode: How speculative decoding is used. If `nil`, inherits the engine's mode (on the
  ///     engine: `.off`).
  ///   - lenience: The lenience factor in [0, 1]. If `nil`, inherits the engine's lenience (on
  ///     the engine: 0).
  public init(mode: SpeculativeDecodingMode? = nil, lenience: Float? = nil) {
    self.mode = mode
    self.lenience = lenience
  }
}

/// Configuration fo the LiteRT-LM `Conversation`.
public struct ConversationConfig {
  // The system message to be used in the conversation.
  public let systemMessage: Message?

  // The initial messages to populate the conversation history.
  public let initialMessages: [Message]

  // The list of tools to be used in the conversation: `Tool` instances, `OpenApiTool`s, or any
  // other `ToolProtocol`.
  public let tools: [ToolProtocol]

  // Configuration for the sampling process.
  // If `nil`, then uses the engine's default values.
  public let samplerConfig: SamplerConfig?

  // The file path to the Text LoRA weights file.
  public let loraPath: String?

  // The file path to the Audio LoRA weights file.
  public let audioLoraPath: String?
  public let enableToolCallStreaming: Bool
  public let thinkingConfig: ThinkingConfig?
  public let automaticToolCalling: Bool
  public let enableResponseFormat: Bool
  public let visualTokenBudget: Int32?
  /// The speculative decoding configuration for this conversation, which overrides
  /// `EngineConfig.speculativeDecodingConfig`. Fields left `nil` inherit the engine's values.
  public let speculativeDecodingConfig: SpeculativeDecodingConfig?

  /// Whether speculative decoding was requested through the deprecated
  /// `init(..., enableSpeculativeDecoding:, ...)`. The request is already reflected in
  /// `speculativeDecodingConfig`.
  @available(*, deprecated, message: "Use speculativeDecodingConfig instead.")
  public var enableSpeculativeDecoding: Bool? { legacyEnableSpeculativeDecoding }
  private var legacyEnableSpeculativeDecoding: Bool? = nil

  /// An optional Jinja chat template string to override the default template defined in the model
  /// metadata for this conversation. If nil, the conversation uses the template defined in the
  /// model metadata.
  public let chatTemplate: String?

  /// - Parameters:
  ///   - systemMessage: The system message to be used in the conversation.
  ///   - initialMessages: The initial messages to populate the conversation history.
  ///   - tools: The list of tools to be used in the conversation, in the order the model reads
  ///     them: `Tool` instances, `OpenApiTool`s, or any other `ToolProtocol`.
  ///   - samplerConfig: Configuration for the sampling process. If `nil`, then uses the engine's
  ///     default values.
  ///   - loraPath: The file path to the Text LoRA weights file.
  ///   - audioLoraPath: The file path to the Audio LoRA weights file.
  ///   - enableToolCallStreaming: Whether to enable conversation tool call streaming.
  ///   - thinkingConfig: Optional configuration for thinking/reasoning generation.
  ///   - automaticToolCalling: Whether to enable automatic tool calling. Default is true.
  ///   - enableResponseFormat: Whether to enable response format (constrained decoding). Default
  ///     is false.
  ///   - visualTokenBudget: Visual token budget.
  ///   - speculativeDecodingConfig: The speculative decoding configuration for this
  ///     conversation. Fields left `nil` (or a `nil` config, the default) inherit the engine's
  ///     configuration.
  ///   - chatTemplate: An optional Jinja chat template string to override the default template defined
  ///     in the model metadata for this conversation. If nil, the conversation uses the template
  ///     defined in the model metadata.
  public init(
    systemMessage: Message? = nil,
    initialMessages: [Message] = [],
    tools: [ToolProtocol] = [],
    samplerConfig: SamplerConfig? = nil,
    loraPath: String? = nil,
    audioLoraPath: String? = nil,
    enableToolCallStreaming: Bool = false,
    thinkingConfig: ThinkingConfig? = nil,
    automaticToolCalling: Bool = true,
    enableResponseFormat: Bool = false,
    visualTokenBudget: Int32? = nil,
    speculativeDecodingConfig: SpeculativeDecodingConfig? = nil,
    chatTemplate: String? = nil
  ) {
    self.systemMessage = systemMessage.flatMap { msg in
      if msg.toString.isEmpty {
        return nil
      }
      return msg.role == .system
        ? msg : Message(contents: msg.contents, role: .system, channels: msg.channels)
    }
    self.initialMessages = initialMessages
    self.tools = tools
    self.samplerConfig = samplerConfig
    self.loraPath = loraPath
    self.audioLoraPath = audioLoraPath
    self.enableToolCallStreaming = enableToolCallStreaming
    self.thinkingConfig = thinkingConfig
    self.automaticToolCalling = automaticToolCalling
    self.enableResponseFormat = enableResponseFormat
    self.visualTokenBudget = visualTokenBudget
    self.speculativeDecodingConfig = speculativeDecodingConfig
    self.chatTemplate = chatTemplate
  }

  /// Deprecated: use `init(..., speculativeDecodingConfig:, ...)` instead.
  ///
  /// `enableSpeculativeDecoding` maps to the mode of `speculativeDecodingConfig`: `true` is `.on`
  /// and `false` is `.off`. If `speculativeDecodingConfig` also sets a mode, that mode takes
  /// precedence. If neither is set, the conversation inherits the engine's mode.
  @available(
    *, deprecated,
    message: "Use init(..., speculativeDecodingConfig:, ...) with mode .on or .off instead."
  )
  public init(
    systemMessage: Message? = nil,
    initialMessages: [Message] = [],
    tools: [ToolProtocol] = [],
    samplerConfig: SamplerConfig? = nil,
    loraPath: String? = nil,
    audioLoraPath: String? = nil,
    enableToolCallStreaming: Bool = false,
    thinkingConfig: ThinkingConfig? = nil,
    automaticToolCalling: Bool = true,
    enableResponseFormat: Bool = false,
    visualTokenBudget: Int32? = nil,
    enableSpeculativeDecoding: Bool?,
    speculativeDecodingConfig: SpeculativeDecodingConfig? = nil,
    chatTemplate: String? = nil
  ) {
    var resolvedSpeculativeDecodingConfig = speculativeDecodingConfig
    if resolvedSpeculativeDecodingConfig?.mode == nil,
      let enableSpeculativeDecoding = enableSpeculativeDecoding
    {
      var config = resolvedSpeculativeDecodingConfig ?? SpeculativeDecodingConfig()
      config.mode = enableSpeculativeDecoding ? .on : .off
      resolvedSpeculativeDecodingConfig = config
    }
    self.init(
      systemMessage: systemMessage,
      initialMessages: initialMessages,
      tools: tools,
      samplerConfig: samplerConfig,
      loraPath: loraPath,
      audioLoraPath: audioLoraPath,
      enableToolCallStreaming: enableToolCallStreaming,
      thinkingConfig: thinkingConfig,
      automaticToolCalling: automaticToolCalling,
      enableResponseFormat: enableResponseFormat,
      visualTokenBudget: visualTokenBudget,
      speculativeDecodingConfig: resolvedSpeculativeDecodingConfig,
      chatTemplate: chatTemplate)
    self.legacyEnableSpeculativeDecoding = enableSpeculativeDecoding
  }
}

/// Configuration of a LiteRT-LM `Session`, see `Engine.createSession(with:)`.
///
/// Every field defaults to `nil`, which keeps the runtime default (or, for
/// `speculativeDecodingConfig`, the engine's configuration).
public struct SessionConfig {
  /// Configuration for the sampling process. If `nil`, uses the model's default sampler
  /// parameters when present, or greedy decoding otherwise.
  public let samplerConfig: SamplerConfig?

  /// The maximum number of tokens to generate per decode. For thinking models, both thinking
  /// (reasoning) tokens and the final response tokens count towards this limit. If `nil`, uses the
  /// runtime default.
  public let maxOutputTokens: Int?

  /// Whether to apply the model's prompt template to the inputs. If `nil`, uses the runtime
  /// default (`true`).
  public let applyPromptTemplate: Bool?

  /// The file path to the text LoRA weights file. Requires `EngineConfig.loraRank`. If `nil`, no
  /// text LoRA is used.
  public let loraPath: String?

  /// The file path to the audio LoRA weights file. Requires `EngineConfig.audioLoraRank`. If
  /// `nil`, no audio LoRA is used.
  public let audioLoraPath: String?

  /// The speculative decoding configuration of this session, which overrides
  /// `EngineConfig.speculativeDecodingConfig`. Fields left `nil` (or a `nil` config) inherit the
  /// engine's values.
  public let speculativeDecodingConfig: SpeculativeDecodingConfig?

  /// - Parameters:
  ///   - samplerConfig: Configuration for the sampling process. If `nil`, uses the model's
  ///     default sampler parameters when present, or greedy decoding otherwise.
  ///   - maxOutputTokens: The maximum number of tokens to generate per decode. If `nil`, uses the
  ///     runtime default.
  ///   - applyPromptTemplate: Whether to apply the model's prompt template to the inputs. If
  ///     `nil`, uses the runtime default (`true`).
  ///   - loraPath: The file path to the text LoRA weights file.
  ///   - audioLoraPath: The file path to the audio LoRA weights file.
  ///   - speculativeDecodingConfig: The speculative decoding configuration of this session.
  ///     Fields left `nil` (or a `nil` config) inherit the engine's configuration.
  /// - Throws: `LiteRTLMError.config(.invalidMaxOutputTokens)` if `maxOutputTokens` is less than
  ///   or equal to 0, or greater than `Int32.max`, the largest value the runtime accepts.
  public init(
    samplerConfig: SamplerConfig? = nil,
    maxOutputTokens: Int? = nil,
    applyPromptTemplate: Bool? = nil,
    loraPath: String? = nil,
    audioLoraPath: String? = nil,
    speculativeDecodingConfig: SpeculativeDecodingConfig? = nil
  ) throws {
    if let maxOutputTokens, maxOutputTokens <= 0 || Int32(exactly: maxOutputTokens) == nil {
      throw LiteRTLMError.config(.invalidMaxOutputTokens)
    }
    self.samplerConfig = samplerConfig
    self.maxOutputTokens = maxOutputTokens
    self.applyPromptTemplate = applyPromptTemplate
    self.loraPath = loraPath
    self.audioLoraPath = audioLoraPath
    self.speculativeDecodingConfig = speculativeDecodingConfig
  }
}

/// Configuration for penalizing repetitive tokens during generation.
public struct RepetitionPenaltyConfig {

  /// A multiplicative penalty applied to a token's logit if that token has appeared at least once
  /// inside the generated window history (e.g., 1.0 = no penalty, 1.2 = moderate penalty).
  ///
  /// Positive logits are divided by this parameter, and negative logits are multiplied
  /// (HuggingFace style). The parameter must be >= 1.0. Values less than 1.0 are automatically
  /// clamped to 1.0 during execution.
  public let repetitionPenalty: Float?

  /// A scalar subtracted from a logit if that token has appeared at least once inside the
  /// generated window history.
  ///
  /// Positive values discourage repetition, while negative values reward repeating tokens
  /// (OpenAI style). Defaults to 0.0.
  public let presencePenalty: Float?

  /// A scalar subtracted from a logit, scaled linearly by the number of times that token has
  /// previously appeared inside the generated window history.
  ///
  /// Positive values discourage repetition, while negative values reward repeating tokens
  /// (OpenAI style). Defaults to 0.0.
  public let frequencyPenalty: Float?

  /// The maximum number of recent tokens in generation history to consider when computing
  /// penalization.
  ///
  /// Tokens generated prior to this window are forgotten. A value of 0 means tracking all
  /// infinite generation history. Must be >= 0. Negative values are clamped to 0 during execution.
  public let windowSize: Int?

  /// - Parameters:
  ///   - repetitionPenalty: A multiplicative penalty applied to a token's logit if that token has
  ///     appeared at least once inside the generated window history.
  ///   - presencePenalty: A scalar subtracted from a logit if that token has appeared at least once
  ///     inside the generated window history.
  ///   - frequencyPenalty: A scalar subtracted from a logit, scaled linearly by the number of times
  ///     that token has previously appeared inside the generated window history.
  ///   - windowSize: The maximum number of recent tokens in generation history to consider.
  public init(
    repetitionPenalty: Float? = nil,
    presencePenalty: Float? = nil,
    frequencyPenalty: Float? = nil,
    windowSize: Int? = nil
  ) {
    self.repetitionPenalty = repetitionPenalty
    self.presencePenalty = presencePenalty
    self.frequencyPenalty = frequencyPenalty
    self.windowSize = windowSize
  }
}

/// Configuration for banning repetitive ngrams during generation.
public struct NoRepeatNgramConfig {

  /// The size of the ngram to ban (e.g. 5 means 5-grams). If set to an integer greater than 0,
  /// all ngrams of that size can only occur once. The logits of the banned tokens will be set to
  /// -inf. The value is clamped to [0, inf) during execution.
  public let noRepeatNgramSize: Int?

  /// The maximum number of recent tokens to consider for banning. Tokens older than this are
  /// forgotten. A value of 0 means track all infinite history. The value is clamped to [0, inf)
  /// during execution. If set less than the ngram size, the window size will be set to the ngram
  /// size to ensure that the ngram can be tracked.
  public let windowSize: Int?

  /// - Parameters:
  ///   - noRepeatNgramSize: The size of the ngram to ban.
  ///   - windowSize: The maximum number of recent tokens in generation history to consider.
  public init(
    noRepeatNgramSize: Int? = nil,
    windowSize: Int? = nil
  ) {
    self.noRepeatNgramSize = noRepeatNgramSize
    self.windowSize = windowSize
  }
}

/// Configuration for suppressing tokens during generation.
public struct SuppressTokensConfig {

  /// The list of token IDs to suppress.
  public let suppressTokens: [Int]

  /// - Parameters:
  ///   - suppressTokens: The list of token IDs to suppress. Can be any sequence of Ints (e.g.
  ///     Array or Set).
  public init<S: Sequence>(suppressTokens: S) where S.Element == Int {
    self.suppressTokens = Array(suppressTokens)
  }
}
