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

import LiteRTLM
import XCTest

/// Returns the full path to a test data resource.
private func testDataPath(forResource resource: String) -> String {
  guard let testSrcdir = ProcessInfo.processInfo.environment["TEST_SRCDIR"] else {
    fatalError("TEST_SRCDIR not set.")
  }
  return "\(testSrcdir)/\(resource)"
}

class EmbeddingEngineTests: XCTestCase {

  private var modelPath: String {
    // swift-format-ignore
    let modelResource =
      "runtime/testdata/test_embedding.litertlm"
    return testDataPath(forResource: modelResource)
  }

  func testEmbeddingOptions_setsDefaultAndCustomValues() {
    let options = EmbeddingOptions()
    XCTAssertNil(options.normalize)
    XCTAssertNil(options.insertSpecialTokens)
    XCTAssertNil(options.outputSize)
    XCTAssertNil(options.visionTokensPerImage)

    let customOptions = EmbeddingOptions(
      normalize: false,
      insertSpecialTokens: true,
      outputSize: 128,
      visionTokensPerImage: 70
    )
    XCTAssertEqual(customOptions.normalize, false)
    XCTAssertEqual(customOptions.insertSpecialTokens, true)
    XCTAssertEqual(customOptions.outputSize, 128)
    XCTAssertEqual(customOptions.visionTokensPerImage, 70)
  }

  func testEmbeddingEngineConfig_setsPropertiesAndStartsUninitialized() async throws {
    let config = EmbeddingEngineConfig(
      modelPath: modelPath,
      backend: .cpu(),
      cacheDir: NSTemporaryDirectory()
    )

    let engine = EmbeddingEngine(config: config)
    let engineConfig = await engine.config

    XCTAssertEqual(engineConfig.modelPath, modelPath)
    XCTAssertEqual(engineConfig.cacheDir, NSTemporaryDirectory())
    XCTAssertNil(engineConfig.minVisionTokensPerImage)
    let isInit = await engine.isInitialized()
    XCTAssertFalse(isInit)
  }

  func testEmbeddingEngineConfig_withMaxInputLengthAndVisionTokens_setsProperties() async throws {
    let config = EmbeddingEngineConfig(
      modelPath: modelPath,
      backend: .cpu(),
      maxInputLength: 512,
      visionTokensPerImage: 280,
      minVisionTokensPerImage: 70
    )

    let engine = EmbeddingEngine(config: config)
    let engineConfig = await engine.config

    XCTAssertEqual(engineConfig.maxInputLength, 512)
    XCTAssertEqual(engineConfig.visionTokensPerImage, 280)
    XCTAssertEqual(engineConfig.minVisionTokensPerImage, 70)
  }

  func testComputeEmbedding_withMaxInputLength_returnsNonEmptyEmbedding() async throws {
    let config = EmbeddingEngineConfig(
      modelPath: modelPath,
      backend: .cpu(),
      maxInputLength: 128
    )
    let engine = EmbeddingEngine(config: config)
    try await engine.initialize()

    let response = try await engine.computeEmbedding(
      contents: [.text("'s")],
      options: EmbeddingOptions(normalize: true)
    )

    XCTAssertFalse(response.embedding.isEmpty)
    await engine.close()
  }

  func testInitialize_withMinVisionTokensPerImage_succeeds() async throws {
    let config = EmbeddingEngineConfig(
      modelPath: modelPath,
      backend: .cpu(),
      minVisionTokensPerImage: 70
    )
    let engine = EmbeddingEngine(config: config)
    try await engine.initialize()

    let response = try await engine.computeEmbedding(contents: [.text("'s")])

    XCTAssertFalse(response.embedding.isEmpty)
    await engine.close()
  }

  func testInitialize_withZeroMinVisionTokensPerImage_succeeds() async throws {
    let config = EmbeddingEngineConfig(
      modelPath: modelPath,
      backend: .cpu(),
      minVisionTokensPerImage: 0
    )
    let engine = EmbeddingEngine(config: config)
    try await engine.initialize()

    let response = try await engine.computeEmbedding(contents: [.text("'s")])

    XCTAssertFalse(response.embedding.isEmpty)
    await engine.close()
  }

  func testInitialize_withMinVisionTokensExceedingVisionTokens_throwsError() async throws {
    let config = EmbeddingEngineConfig(
      modelPath: modelPath,
      backend: .cpu(),
      visionTokensPerImage: 140,
      minVisionTokensPerImage: 280
    )
    let engine = EmbeddingEngine(config: config)

    do {
      try await engine.initialize()
      XCTFail("Expected initialization failure")
    } catch let error as LiteRTLMError {
      XCTAssertEqual(error, .embeddingEngine(.failedToCreateEngine))
      guard case .embeddingEngine(.failedToCreateEngine(let message)) = error else {
        XCTFail("Expected failedToCreateEngine error, got \(error)")
        return
      }
      XCTAssertTrue(
        message.contains(
          "min_vision_tokens_per_image (280) cannot be greater than vision_tokens_per_image (140)"
        ),
        "Unexpected error message: \(message)"
      )
    }
  }

  func testInitialize_withNegativeMinVisionTokens_throwsError() async throws {
    let config = EmbeddingEngineConfig(
      modelPath: modelPath,
      backend: .cpu(),
      minVisionTokensPerImage: -1
    )
    let engine = EmbeddingEngine(config: config)

    do {
      try await engine.initialize()
      XCTFail("Expected initialization failure")
    } catch let error as LiteRTLMError {
      XCTAssertEqual(error, .embeddingEngine(.failedToCreateSettings))
      guard case .embeddingEngine(.failedToCreateSettings(let message)) = error else {
        XCTFail("Expected failedToCreateSettings error, got \(error)")
        return
      }
      XCTAssertTrue(
        message.contains("minVisionTokensPerImage must be in 0...\(Int32.max), got -1"),
        "Unexpected error message: \(message)"
      )
    }
  }

  func testInitialize_withMinVisionTokensAboveInt32Max_throwsError() async throws {
    let aboveInt32Max = Int(Int32.max) + 1
    let config = EmbeddingEngineConfig(
      modelPath: modelPath,
      backend: .cpu(),
      minVisionTokensPerImage: aboveInt32Max
    )
    let engine = EmbeddingEngine(config: config)

    do {
      try await engine.initialize()
      XCTFail("Expected initialization failure")
    } catch let error as LiteRTLMError {
      XCTAssertEqual(error, .embeddingEngine(.failedToCreateSettings))
      guard case .embeddingEngine(.failedToCreateSettings(let message)) = error else {
        XCTFail("Expected failedToCreateSettings error, got \(error)")
        return
      }
      XCTAssertTrue(
        message.contains(
          "minVisionTokensPerImage must be in 0...\(Int32.max), got \(aboveInt32Max)"),
        "Unexpected error message: \(message)"
      )
    }
  }

  func testComputeEmbedding_withoutBackend_returnsNonEmptyEmbedding() async throws {
    // No backend lets the engine choose its default, which is CPU on iOS and macOS.
    let config = EmbeddingEngineConfig(modelPath: modelPath)
    XCTAssertNil(config.backend)
    let engine = EmbeddingEngine(config: config)
    try await engine.initialize()

    let response = try await engine.computeEmbedding(
      contents: [.text("'s")],
      options: EmbeddingOptions(normalize: true)
    )

    XCTAssertFalse(response.embedding.isEmpty)
    await engine.close()
  }

  func testComputeEmbedding_withCpuThreadCount_returnsNonEmptyEmbedding() async throws {
    let config = EmbeddingEngineConfig(
      modelPath: modelPath,
      backend: .cpu(threadCount: 4)
    )
    let engine = EmbeddingEngine(config: config)
    try await engine.initialize()

    let response = try await engine.computeEmbedding(
      contents: [.text("'s")],
      options: EmbeddingOptions(normalize: true)
    )

    XCTAssertFalse(response.embedding.isEmpty)
    await engine.close()
  }

  func testComputeEmbedding_returnsNormalizedAndTruncatedEmbeddings() async throws {
    let config = EmbeddingEngineConfig(
      modelPath: modelPath,
      backend: .cpu()
    )
    let engine = EmbeddingEngine(config: config)
    try await engine.initialize()

    // Test with default options (nil options respect engine defaults)
    let responseDefault = try await engine.computeEmbedding(
      contents: [.text("'s")]
    )
    XCTAssertFalse(responseDefault.embedding.isEmpty)

    // Test with explicit normalized options
    let response = try await engine.computeEmbedding(
      contents: [.text("'s")],
      options: EmbeddingOptions(normalize: true)
    )

    XCTAssertFalse(response.embedding.isEmpty)

    // Verify L2 normalization
    var sumSquares: Float = 0.0
    for val in response.embedding {
      sumSquares += val * val
    }
    let norm = sqrt(sumSquares)
    XCTAssertEqual(norm, 1.0, accuracy: 1e-4)

    // Test with outputSize set to truncate
    let responseTruncated = try await engine.computeEmbedding(
      contents: [.text("'s")],
      options: EmbeddingOptions(normalize: true, outputSize: 64)
    )
    XCTAssertEqual(responseTruncated.embedding.count, 64)
    var truncatedSumSquares: Float = 0.0
    for val in responseTruncated.embedding {
      truncatedSumSquares += val * val
    }
    let truncatedNorm = sqrt(truncatedSumSquares)
    XCTAssertEqual(truncatedNorm, 1.0, accuracy: 1e-4)

    await engine.close()
  }

  func testComputeEmbeddingBatch_returnsNonEmptyAndTruncatedEmbeddings() async throws {
    let config = EmbeddingEngineConfig(
      modelPath: modelPath,
      backend: .cpu()
    )
    let engine = EmbeddingEngine(config: config)
    try await engine.initialize()

    let responses = try await engine.computeEmbeddingBatch(
      contentsBatch: [[.text("'s")], [.text("'s")]],
      options: EmbeddingOptions(normalize: true)
    )

    XCTAssertEqual(responses.count, 2)
    XCTAssertFalse(responses[0].embedding.isEmpty)
    XCTAssertFalse(responses[1].embedding.isEmpty)
    XCTAssertEqual(responses[0].embedding.count, responses[1].embedding.count)

    // Test batch with outputSize set to truncate
    let responsesTruncated = try await engine.computeEmbeddingBatch(
      contentsBatch: [[.text("'s")], [.text("'s")]],
      options: EmbeddingOptions(normalize: true, outputSize: 64)
    )
    XCTAssertEqual(responsesTruncated.count, 2)
    XCTAssertEqual(responsesTruncated[0].embedding.count, 64)
    XCTAssertEqual(responsesTruncated[1].embedding.count, 64)

    await engine.close()
  }

  func testComputeEmbedding_whenUninitialized_throwsNotInitializedError() async throws {
    let config = EmbeddingEngineConfig(
      modelPath: modelPath,
      backend: .cpu()
    )
    let engine = EmbeddingEngine(config: config)

    do {
      _ = try await engine.computeEmbedding(contents: [.text("'s")])
      XCTFail("Expected uninitialized error")
    } catch let error as LiteRTLMError {
      XCTAssertEqual(error, .embeddingEngine(.notInitialized))
    }
  }

  func testInitialize_withInvalidPath_throwsError() async throws {
    let config = EmbeddingEngineConfig(
      modelPath: "/invalid/path/nonexistent.litertlm",
      backend: .cpu()
    )
    let engine = EmbeddingEngine(config: config)

    do {
      try await engine.initialize()
      XCTFail("Expected initialization failure")
    } catch let error as LiteRTLMError {
      XCTAssertEqual(error, .embeddingEngine(.failedToCreateEngine))
      guard case .embeddingEngine(.failedToCreateEngine(let message)) = error else {
        XCTFail("Expected failedToCreateEngine error, got \(error)")
        return
      }
      XCTAssertFalse(message.isEmpty, "Expected non-empty error message from native layer")
      XCTAssertTrue(error.localizedDescription.contains(message))
      XCTAssertNil(LiteRTLMError.getLastErrorMessage())
      // The native failure reports the code of its native status.
      let statusCode = try XCTUnwrap(error.statusCode)
      XCTAssertNotEqual(statusCode, .ok)
      XCTAssertTrue(message.contains("failed with status \(statusCode.rawValue): "), message)
    } catch {
      XCTFail("Unexpected error: \(error)")
    }
  }

  func testComputeEmbedding_UnsupportedToolResponseThrows() async throws {
    let config = EmbeddingEngineConfig(
      modelPath: modelPath,
      backend: .cpu()
    )
    let engine = EmbeddingEngine(config: config)
    try await engine.initialize()

    do {
      let toolResponse = Content.toolResponse(name: "test", response: [:])
      _ = try await engine.computeEmbedding(contents: [toolResponse])
      XCTFail("Expected failedToCreateInputData error")
    } catch let error as LiteRTLMError {
      XCTAssertEqual(error, .embeddingEngine(.failedToCreateInputData))
      guard case .embeddingEngine(.failedToCreateInputData(let message)) = error else {
        XCTFail("Expected failedToCreateInputData error, got \(error)")
        return
      }
      XCTAssertTrue(message.contains("Tool responses are not supported"))
    }
    await engine.close()
  }

  func testComputeEmbedding_UnsupportedVideoFramesThrows() async throws {
    let config = EmbeddingEngineConfig(
      modelPath: modelPath,
      backend: .cpu()
    )
    let engine = EmbeddingEngine(config: config)
    try await engine.initialize()

    do {
      let videoFrames = Content.videoFrames([.imageFile("/tmp/frame.png")])
      _ = try await engine.computeEmbedding(contents: [videoFrames])
      XCTFail("Expected failedToCreateInputData error")
    } catch let error as LiteRTLMError {
      XCTAssertEqual(error, .embeddingEngine(.failedToCreateInputData))
      guard case .embeddingEngine(.failedToCreateInputData(let message)) = error else {
        XCTFail("Expected failedToCreateInputData error, got \(error)")
        return
      }
      XCTAssertTrue(message.contains("Video frames are not yet natively supported"))
    }
    await engine.close()
  }

  func testComputeEmbedding_InvalidImageFilePathThrows() async throws {
    let config = EmbeddingEngineConfig(
      modelPath: modelPath,
      backend: .cpu()
    )
    let engine = EmbeddingEngine(config: config)
    try await engine.initialize()

    do {
      let content = Content.imageFile("/non/existent/image.png")
      _ = try await engine.computeEmbedding(contents: [content])
      XCTFail("Expected failedToCreateInputData error")
    } catch let error as LiteRTLMError {
      XCTAssertEqual(error, .embeddingEngine(.failedToCreateInputData))
      guard case .embeddingEngine(.failedToCreateInputData(let message)) = error else {
        XCTFail("Expected failedToCreateInputData error, got \(error)")
        return
      }
      XCTAssertTrue(message.contains("Failed to read image file"))
    }
    await engine.close()
  }

  func testComputeEmbedding_InvalidAudioFilePathThrows() async throws {
    let config = EmbeddingEngineConfig(
      modelPath: modelPath,
      backend: .cpu()
    )
    let engine = EmbeddingEngine(config: config)
    try await engine.initialize()

    do {
      let content = Content.audioFile("/non/existent/audio.wav")
      _ = try await engine.computeEmbedding(contents: [content])
      XCTFail("Expected failedToCreateInputData error")
    } catch let error as LiteRTLMError {
      XCTAssertEqual(error, .embeddingEngine(.failedToCreateInputData))
      guard case .embeddingEngine(.failedToCreateInputData(let message)) = error else {
        XCTFail("Expected failedToCreateInputData error, got \(error)")
        return
      }
      XCTAssertTrue(message.contains("Failed to read audio file"))
    }
    await engine.close()
  }
}
