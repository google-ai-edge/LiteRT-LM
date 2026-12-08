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
import XCTest

@testable import LiteRTLM

private func testDataPath(forResource resource: String) -> String {
  guard let testSrcdir = ProcessInfo.processInfo.environment["TEST_SRCDIR"] else {
    fatalError("TEST_SRCDIR not set.")
  }
  return "\(testSrcdir)/\(resource)"
}

private final class LockedBox<T>: @unchecked Sendable {
  private let lock = NSLock()
  private var storage: T
  init(_ value: T) { self.storage = value }
  var value: T {
    get {
      lock.lock()
      defer { lock.unlock() }
      return storage
    }
    set {
      lock.lock()
      defer { lock.unlock() }
      storage = newValue
    }
  }
}

private enum MockHTTPAction: Sendable {
  case response(
    statusCode: Int, headers: [String: String] = [:], chunks: [Data] = [], cl: Int64? = 0)
  case nonHTTPResponse
  case redirect(statusCode: Int, location: URL, deliverResponse: Bool = false)
  case error(Error)
}

private final class MockURLProtocol: URLProtocol {
  static let handlerBox = LockedBox<(@Sendable (URLRequest) -> MockHTTPAction)?>(nil)

  override class func canInit(with request: URLRequest) -> Bool { true }
  override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
  override func stopLoading() {}

  override func startLoading() {
    guard let handler = Self.handlerBox.value, let url = request.url else {
      client?.urlProtocol(self, didFailWithError: URLError(.badServerResponse))
      return
    }
    switch handler(request) {
    case .error(let err):
      client?.urlProtocol(self, didFailWithError: err)
    case .nonHTTPResponse:
      let resp = URLResponse(
        url: url, mimeType: nil, expectedContentLength: 0, textEncodingName: nil)
      client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
      client?.urlProtocolDidFinishLoading(self)
    case .redirect(let statusCode, let location, let deliverResponse):
      let resp = HTTPURLResponse(
        url: url, statusCode: statusCode, httpVersion: "HTTP/1.1",
        headerFields: ["Location": location.absoluteString])!
      var next = URLRequest(url: location)
      next.httpMethod = request.httpMethod
      next.allHTTPHeaderFields = request.allHTTPHeaderFields
      client?.urlProtocol(self, wasRedirectedTo: next, redirectResponse: resp)
      if deliverResponse {
        client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
        client?.urlProtocolDidFinishLoading(self)
      }
    case .response(let statusCode, var headers, let chunks, let cl):
      if let cl { headers["Content-Length"] = "\(cl)" }
      let resp = HTTPURLResponse(
        url: url, statusCode: statusCode, httpVersion: "HTTP/1.1", headerFields: headers)!
      client?.urlProtocol(self, didReceive: resp, cacheStoragePolicy: .notAllowed)
      for chunk in chunks { client?.urlProtocol(self, didLoad: chunk) }
      client?.urlProtocolDidFinishLoading(self)
    }
  }
}

private func parseRangeHeader(_ rangeHeader: String?, totalLength: Int) -> (Int, Int) {
  guard let rangeHeader, rangeHeader.hasPrefix("bytes=") else { return (0, totalLength) }
  let parts = rangeHeader.dropFirst(6).split(separator: "-")
  let start = min(Int(parts[0]) ?? 0, totalLength)
  let endExclusive = min((Int(parts[1]) ?? (totalLength - 1)) + 1, totalLength)
  return (start, endExclusive)
}

final class ModelSyncTests: XCTestCase {

  private var tempDirURL: URL!
  private var remoteModelURL: URL!

  override func setUpWithError() throws {
    try super.setUpWithError()
    MockURLProtocol.handlerBox.value = nil
    tempDirURL = FileManager.default.temporaryDirectory
      .appendingPathComponent("ModelSyncTests_\(UUID().uuidString)")
    try FileManager.default.createDirectory(at: tempDirURL, withIntermediateDirectories: true)
    // Multi-section v1.9 model (8 sections with SHA-256 digests, ~966 KB).
    // swift-format-ignore
    let resource =
      "runtime/testdata/test_lm_tflite_weights.litertlm"
    remoteModelURL = URL(fileURLWithPath: testDataPath(forResource: resource))
  }

  override func tearDownWithError() throws {
    MockURLProtocol.handlerBox.value = nil
    if let tempDirURL { try? FileManager.default.removeItem(at: tempDirURL) }
    try super.tearDownWithError()
  }

  /// Copies `remoteModelURL` and flips one hex digit of its first section's SHA-256 hash so 7 of 8
  /// sections remain reusable (~96%) and 1 section (~32 KB) requires differential download.
  private func createMutatedLocalCopy() throws -> URL {
    var data = try Data(contentsOf: remoteModelURL)
    var headerEnd = 0
    for i in 0..<8 { headerEnd |= Int(data[24 + i]) << (i * 8) }
    let isHex: (UInt8) -> Bool = { ($0 >= 48 && $0 <= 57) || ($0 >= 97 && $0 <= 102) }
    var run = 0
    for i in 32..<min(headerEnd, data.count) {
      run = isHex(data[i]) ? run + 1 : 0
      if run == 64 {
        let start = i - 63
        data[start] = data[start] == UInt8(ascii: "0") ? UInt8(ascii: "1") : UInt8(ascii: "0")
        break
      }
    }
    let localURL = tempDirURL.appendingPathComponent("local_v1.litertlm")
    try data.write(to: localURL)
    return localURL
  }

  func testPlanSync_FullDifferentialUpToDateAndOptions() throws {
    let localURL = try createMutatedLocalCopy()
    let remoteSize = UInt64(try Data(contentsOf: remoteModelURL).count)

    // No local model -> full download.
    let fullPlan = try ModelSync.planSync(localPath: nil, remote: remoteModelURL.path)
    XCTAssertFalse(fullPlan.isUpToDate)
    XCTAssertEqual(fullPlan.totalRemoteSize, remoteSize)
    XCTAssertEqual(fullPlan.bytesToDownload, remoteSize)
    XCTAssertEqual(fullPlan.bytesToReuse, 0)
    XCTAssertTrue(fullPlan.format().contains("LiteRT-LM Sync Plan"))
    XCTAssertEqual(fullPlan.description, fullPlan.format())

    // Mutated local model -> differential plan reuses 7 unchanged sections.
    let diffPlan = try ModelSync.planSync(localPath: localURL.path, remote: remoteModelURL.path)
    XCTAssertFalse(diffPlan.isUpToDate)
    XCTAssertGreaterThan(diffPlan.bytesToReuse, 800_000)
    XCTAssertGreaterThan(diffPlan.bytesToDownload, 0)
    XCTAssertLessThan(diffPlan.bytesToDownload, remoteSize / 10)
    XCTAssertTrue(diffPlan.format().contains("DIFFERENTIAL"))
    XCTAssertEqual(
      diffPlan, try ModelSync.planSync(localPath: localURL.path, remote: remoteModelURL.path))

    // Identical model -> up-to-date.
    let samePlan = try ModelSync.planSync(
      localPath: remoteModelURL.path, remote: remoteModelURL.path)
    XCTAssertTrue(samePlan.isUpToDate)
    XCTAssertEqual(samePlan.bytesToDownload, 0)

    // Low fullDownloadThreshold overrides native default and forces full download.
    let forcedFull = try ModelSync.planSync(
      localPath: localURL.path, remote: remoteModelURL.path,
      options: SyncOptions(fullDownloadThreshold: 0.01))
    XCTAssertEqual(forcedFull.bytesToReuse, 0)
    XCTAssertEqual(forcedFull.bytesToDownload, remoteSize)
    XCTAssertTrue(forcedFull.format().contains("FULL DOWNLOAD"))

    // Invalid thresholds are rejected.
    for bad in [-0.1, 1.5, Double.nan] {
      XCTAssertThrowsError(
        try ModelSync.planSync(
          localPath: localURL.path, remote: remoteModelURL.path,
          options: SyncOptions(fullDownloadThreshold: bad))
      ) { error in
        guard case LiteRTLMError.modelSync(.failedToCreateOptions) = error else {
          return XCTFail("Expected failedToCreateOptions, got \(error)")
        }
      }
    }
  }

  func testUpdateModel_DifferentialInPlaceAndRangeFallback() throws {
    let localURL = try createMutatedLocalCopy()
    let remoteData = try Data(contentsOf: remoteModelURL)

    var downloadedBytes = 0
    let countingFetcher: RangeFetcher = { startByte, endByte, writeChunk in
      let start = min(Int(startByte), remoteData.count)
      let endExclusive = min(Int(endByte) + 1, remoteData.count)
      if endExclusive > start {
        downloadedBytes += endExclusive - start
        XCTAssertTrue(writeChunk(remoteData.subdata(in: start..<endExclusive)))
      }
    }

    // Differential update downloads only header + changed section (<10% of model).
    let diffOut = tempDirURL.appendingPathComponent("diff_synced.litertlm")
    try ModelSync.updateModel(
      localPath: localURL.path, outputPath: diffOut.path, remote: countingFetcher)
    XCTAssertEqual(try Data(contentsOf: diffOut), remoteData)
    XCTAssertLessThan(downloadedBytes, remoteData.count / 10)

    // In-place update (localPath == outputPath) + up-to-date verification.
    let inPlaceURL = tempDirURL.appendingPathComponent("in_place.litertlm")
    try FileManager.default.copyItem(at: localURL, to: inPlaceURL)
    try ModelSync.updateModel(
      localPath: inPlaceURL.path, outputPath: inPlaceURL.path, remote: remoteModelURL.path)
    XCTAssertEqual(try Data(contentsOf: inPlaceURL), remoteData)
    XCTAssertTrue(
      try ModelSync.planSync(localPath: inPlaceURL.path, remote: remoteModelURL.path).isUpToDate)

    // Servers returning range-unsupported errors (200/rangeHeaderIgnored or 416) fall back to full
    // download.
    let rangeErrors: [Error] = [
      LiteRTLMError.modelSync(.rangeHeaderIgnored("Server returned HTTP 200 OK")),
      LiteRTLMError.modelSync(.httpStatusError(statusCode: 416, message: "Range Not Satisfiable")),
    ]
    for (idx, rangeErr) in rangeErrors.enumerated() {
      let fallbackOut = tempDirURL.appendingPathComponent("fallback_\(idx).litertlm")
      let rangeRejectingFetcher: RangeFetcher = { startByte, endByte, writeChunk in
        if startByte > 0 { throw rangeErr }
        let endExclusive = min(Int(endByte) + 1, remoteData.count)
        XCTAssertTrue(writeChunk(remoteData.subdata(in: 0..<endExclusive)))
      }
      try ModelSync.updateModel(
        localPath: nil, outputPath: fallbackOut.path, remote: rangeRejectingFetcher)
      XCTAssertEqual(try Data(contentsOf: fallbackOut), remoteData)
    }
  }

  func testCacheSync_UpdatesAndOfflineFallbackSemantics() throws {
    let localURL = try createMutatedLocalCopy()
    let cacheDir = tempDirURL.appendingPathComponent("cache").path

    let v1Path = try ModelSync.cacheSync(
      cacheDir: cacheDir, modelID: "m", remote: remoteModelURL.path)
    XCTAssertEqual(
      try Data(contentsOf: URL(fileURLWithPath: v1Path)), try Data(contentsOf: remoteModelURL))

    // Overwrite cached file with mutated v1 copy, then differentially sync back to remoteModelURL.
    try Data(contentsOf: localURL).write(to: URL(fileURLWithPath: v1Path))
    let v2Path = try ModelSync.cacheSync(
      cacheDir: cacheDir, modelID: "m", remote: remoteModelURL.path)
    XCTAssertEqual(v2Path, v1Path)
    XCTAssertEqual(
      try Data(contentsOf: URL(fileURLWithPath: v2Path)), try Data(contentsOf: remoteModelURL))

    // Transient failures fall back to the existing valid cached model.
    let transientErrors: [Error] = [
      URLError(.notConnectedToInternet),
      URLError(.timedOut),
      LiteRTLMError.modelSync(.httpStatusError(statusCode: 408, message: "Request Timeout")),
      LiteRTLMError.modelSync(.httpStatusError(statusCode: 503, message: "Unavailable")),
    ]
    for err in transientErrors {
      XCTAssertEqual(
        try ModelSync.cacheSync(cacheDir: cacheDir, modelID: "m", remote: { _, _, _ in throw err }),
        v2Path)
    }

    // Permanent / security / unknown errors must NOT fall back.
    struct UnexpectedError: Error {}
    let nonTransientErrors: [Error] = [
      LiteRTLMError.modelSync(.httpStatusError(statusCode: 404, message: "Not Found")),
      LiteRTLMError.modelSync(.httpStatusError(statusCode: 401, message: "Unauthorized")),
      LiteRTLMError.modelSync(.invalidURL("ftp://example.com/m")),
      URLError(.serverCertificateUntrusted),
      UnexpectedError(),
    ]
    for err in nonTransientErrors {
      XCTAssertThrowsError(
        try ModelSync.cacheSync(cacheDir: cacheDir, modelID: "m", remote: { _, _, _ in throw err })
      ) { error in
        guard case LiteRTLMError.modelSync(.failedToCacheSync) = error else {
          return XCTFail("Expected failedToCacheSync, got \(error)")
        }
      }
    }
  }

  func testHTTPRangeFetcher_StreamingAndHeaders() throws {
    let localURL = try createMutatedLocalCopy()
    let remoteData = try Data(contentsOf: remoteModelURL)
    let capturedHeaders = LockedBox<[String: String]>([:])

    MockURLProtocol.handlerBox.value = { request in
      let headers = request.allHTTPHeaderFields ?? [:]
      guard let url = request.url, url.host == "models.example.com", url.path == "/model.litertlm"
      else { return .response(statusCode: 404) }
      capturedHeaders.value = headers
      let (s, e) = parseRangeHeader(headers["Range"], totalLength: remoteData.count)
      let slice = remoteData.subdata(in: s..<e)
      let mid = slice.count / 2
      let chunks = mid > 0 ? [Data(slice.prefix(mid)), Data(slice.dropFirst(mid))] : [slice]
      return .response(statusCode: 206, chunks: chunks, cl: Int64(slice.count))
    }

    // Streaming differential update + caller Range/Accept-Encoding cannot override.
    let fetcher = ModelSync.createHTTPRangeFetcher(
      url: "https://models.example.com/model.litertlm",
      headers: ["range": "bytes=0-1", "accept-encoding": "gzip", "X-Custom": "preserved"],
      protocolClasses: [MockURLProtocol.self])
    let syncedURL = tempDirURL.appendingPathComponent("http_synced.litertlm")
    try ModelSync.updateModel(localPath: localURL.path, outputPath: syncedURL.path, remote: fetcher)
    XCTAssertEqual(try Data(contentsOf: syncedURL), remoteData)
    XCTAssertNotEqual(capturedHeaders.value["Range"], "bytes=0-1")
    XCTAssertEqual(capturedHeaders.value["Accept-Encoding"], "identity")
    XCTAssertEqual(capturedHeaders.value["X-Custom"], "preserved")
  }

  func testHTTPRangeFetcher_LimitsAndErrors() throws {
    let payload = Data("0123456789abcdef".utf8)

    MockURLProtocol.handlerBox.value = { request in
      guard let url = request.url else { return .error(URLError(.badURL)) }
      switch url.path {
      case "/ignored-200":
        return .response(statusCode: 200, chunks: [payload], cl: Int64(payload.count))
      case "/oversized-cl":
        return .response(statusCode: 206, chunks: [Data(repeating: 0, count: 100)], cl: 100)
      case "/oversized-stream":
        return .response(
          statusCode: 206, chunks: [Data(repeating: 1, count: 6), Data(repeating: 2, count: 8)],
          cl: nil)
      case "/truncated":
        return .response(statusCode: 206, chunks: [Data("12345".utf8)], cl: 50)
      case "/not-found":
        return .response(statusCode: 404)
      case "/non-http":
        return .nonHTTPResponse
      case "/transport-error":
        return .error(URLError(.timedOut))
      case "/ok":
        return .response(statusCode: 206, chunks: [payload.prefix(4)], cl: 4)
      default:
        return .response(statusCode: 500)
      }
    }

    let protos: [AnyClass] = [MockURLProtocol.self]

    for path in ["/ignored-200", "/oversized-cl", "/oversized-stream"] {
      let f = ModelSync.createHTTPRangeFetcher(
        url: "https://models.example.com\(path)", protocolClasses: protos)
      XCTAssertThrowsError(
        try f(path == "/ignored-200" ? 10 : 0, path == "/ignored-200" ? 20 : 9, { _ in true })
      ) {
        guard case LiteRTLMError.modelSync(.rangeHeaderIgnored) = $0 else {
          return XCTFail("Expected rangeHeaderIgnored for \(path), got \($0)")
        }
      }
    }

    let truncFetcher = ModelSync.createHTTPRangeFetcher(
      url: "https://models.example.com/truncated", protocolClasses: protos)
    XCTAssertThrowsError(try truncFetcher(0, 49, { _ in true })) {
      XCTAssertEqual(($0 as? URLError)?.code, .networkConnectionLost)
    }
    let cacheDir = tempDirURL.appendingPathComponent("trunc_cache").path
    let cached = try ModelSync.cacheSync(
      cacheDir: cacheDir, modelID: "m", remote: remoteModelURL.path)
    XCTAssertEqual(
      try ModelSync.cacheSync(cacheDir: cacheDir, modelID: "m", remote: truncFetcher), cached)

    XCTAssertThrowsError(
      try ModelSync.createHTTPRangeFetcher(
        url: "https://models.example.com/not-found", protocolClasses: protos)(0, 9, { _ in true })
    ) {
      guard case LiteRTLMError.modelSync(.httpStatusError(let code, _)) = $0 else {
        return XCTFail("Expected httpStatusError, got \($0)")
      }
      XCTAssertEqual(code, 404)
    }
    XCTAssertThrowsError(
      try ModelSync.createHTTPRangeFetcher(
        url: "https://models.example.com/non-http", protocolClasses: protos)(0, 9, { _ in true })
    ) { XCTAssertEqual(($0 as? URLError)?.code, .badServerResponse) }
    XCTAssertThrowsError(
      try ModelSync.createHTTPRangeFetcher(
        url: "https://models.example.com/transport-error", protocolClasses: protos)(
          0, 9, { _ in true })
    ) { XCTAssertEqual(($0 as? URLError)?.code, .timedOut) }
    XCTAssertThrowsError(
      try ModelSync.createHTTPRangeFetcher(
        url: "https://models.example.com/ok", protocolClasses: protos)(0, 3, { _ in false })
    ) { XCTAssertEqual(($0 as NSError).code, Int(EIO)) }
  }

  func testHTTPRangeFetcher_RedirectsAndCredentialStripping() throws {
    let payload = Data("0123456789abcdef".utf8)
    let sameOriginHeaders = LockedBox<[String: String]>([:])
    let crossOriginHeaders = LockedBox<[String: String]>([:])

    MockURLProtocol.handlerBox.value = { request in
      let headers = request.allHTTPHeaderFields ?? [:]
      guard let url = request.url else { return .error(URLError(.badURL)) }
      switch (url.host, url.path) {
      case ("origin.example.com", "/same"):
        return .redirect(
          statusCode: 302, location: URL(string: "https://origin.example.com/same-dst")!)
      case ("origin.example.com", "/same-dst"):
        sameOriginHeaders.value = headers
        let (s, e) = parseRangeHeader(headers["Range"], totalLength: payload.count)
        let slice = payload.subdata(in: s..<e)
        return .response(statusCode: 206, chunks: [slice], cl: Int64(slice.count))
      case ("origin.example.com", "/cross"):
        return .redirect(
          statusCode: 307, location: URL(string: "https://cdn.other.example/dst")!)
      case ("cdn.other.example", "/dst"):
        crossOriginHeaders.value = headers
        let (s, e) = parseRangeHeader(headers["Range"], totalLength: payload.count)
        let slice = payload.subdata(in: s..<e)
        return .response(statusCode: 206, chunks: [slice], cl: Int64(slice.count))
      case ("origin.example.com", "/bad-scheme"):
        return .redirect(
          statusCode: 302, location: URL(string: "file:///etc/passwd")!, deliverResponse: true)
      case ("origin.example.com", "/loop"):
        return .redirect(statusCode: 302, location: URL(string: "https://origin.example.com/loop")!)
      default:
        return .response(statusCode: 500)
      }
    }

    let protos: [AnyClass] = [MockURLProtocol.self]

    // Same-origin redirect keeps credentials.
    var received = Data()
    try ModelSync.createHTTPRangeFetcher(
      url: "https://origin.example.com/same",
      headers: ["Authorization": "Bearer secret", "Cookie": "s=1"],
      protocolClasses: protos)(2, 5) {
        received.append($0)
        return true
      }
    XCTAssertEqual(received, Data("2345".utf8))
    XCTAssertEqual(sameOriginHeaders.value["Authorization"], "Bearer secret")
    XCTAssertEqual(sameOriginHeaders.value["Cookie"], "s=1")

    // Cross-origin redirect strips credential headers while preserving non-credential headers.
    received = Data()
    try ModelSync.createHTTPRangeFetcher(
      url: "https://origin.example.com/cross",
      headers: [
        "Authorization": "Bearer secret",
        "Cookie": "s=1",
        "Proxy-Authorization": "Basic x",
        "X-Custom": "kept",
      ],
      protocolClasses: protos)(0, 3) {
        received.append($0)
        return true
      }
    XCTAssertEqual(received, Data("0123".utf8))
    XCTAssertNil(crossOriginHeaders.value["Authorization"])
    XCTAssertNil(crossOriginHeaders.value["Cookie"])
    XCTAssertNil(crossOriginHeaders.value["Proxy-Authorization"])
    XCTAssertEqual(crossOriginHeaders.value["X-Custom"], "kept")

    // Bad redirect scheme (including follow-up didReceive after failureError is set) & redirect
    // loop.
    XCTAssertThrowsError(
      try ModelSync.createHTTPRangeFetcher(
        url: "https://origin.example.com/bad-scheme", protocolClasses: protos)(0, 3, { _ in true })
    ) {
      guard case LiteRTLMError.modelSync(.invalidURL) = $0 else {
        return XCTFail("Expected invalidURL, got \($0)")
      }
    }
    XCTAssertThrowsError(
      try ModelSync.createHTTPRangeFetcher(
        url: "https://origin.example.com/loop", protocolClasses: protos)(0, 3, { _ in true })
    ) { XCTAssertEqual(($0 as? URLError)?.code, .httpTooManyRedirects) }
  }

  func testValidationAndErrorDescriptions() throws {
    for badURL in ["ftp://example.com/m", "http://", "https://example.com/has space"] {
      XCTAssertThrowsError(try ModelSync.createHTTPRangeFetcher(url: badURL)(0, 10, { _ in true }))
      {
        guard case LiteRTLMError.modelSync(.invalidURL) = $0 else {
          return XCTFail("Expected invalidURL for \(badURL), got \($0)")
        }
      }
    }
    for badTimeout in [0.0, -5.0, Double.infinity, Double.nan] {
      XCTAssertThrowsError(
        try ModelSync.createRangeFetcher(source: "https://example.com/m", timeout: badTimeout)(
          0, 10, { _ in true })
      ) {
        guard case LiteRTLMError.modelSync(.invalidArgument) = $0 else {
          return XCTFail("Expected invalidArgument, got \($0)")
        }
      }
    }
    let httpFetcher = ModelSync.createHTTPRangeFetcher(url: "https://example.com/m")
    for (s, e) in [(10 as UInt64, 5 as UInt64), (0, UInt64.max)] {
      XCTAssertThrowsError(try httpFetcher(s, e, { _ in true })) {
        guard case LiteRTLMError.modelSync(.invalidRange) = $0 else {
          return XCTFail("Expected invalidRange, got \($0)")
        }
      }
    }
    let missingFile = ModelSync.createFileRangeFetcher(
      path: tempDirURL.appendingPathComponent("missing.litertlm").path)
    XCTAssertThrowsError(try missingFile(0, UInt64.max, { _ in true }))
    XCTAssertThrowsError(try missingFile(0, 10, { _ in true }))
    XCTAssertThrowsError(
      try ModelSync.createFileRangeFetcher(path: remoteModelURL.path)(0, 10, { _ in false })
    ) { XCTAssertEqual(($0 as NSError).code, Int(EIO)) }

    let descriptionCases: [(LiteRTLMError.ModelSyncError, String)] = [
      (.failedToCreateOptions(""), "Failed to create model sync options."),
      (.failedToCreateOptions("bad"), "Failed to create model sync options: bad"),
      (.failedToPlanSync(""), "Failed to compute model sync plan."),
      (.failedToPlanSync("bad"), "Failed to compute model sync plan: bad"),
      (.failedToUpdateModel(""), "Failed to update model."),
      (.failedToUpdateModel("bad"), "Failed to update model: bad"),
      (.failedToCacheSync(""), "Failed to sync cached model."),
      (.failedToCacheSync("bad"), "Failed to sync cached model: bad"),
      (.invalidURL("ftp://bad"), "Invalid URL: ftp://bad"),
      (.invalidRange("5-1"), "Invalid range: 5-1"),
      (.invalidArgument("timeout"), "Invalid argument: timeout"),
      (.httpStatusError(statusCode: 404, message: ""), "HTTP 404"),
      (.httpStatusError(statusCode: 404, message: "not found"), "HTTP 404: not found"),
      (.rangeHeaderIgnored("200 OK"), "Server ignored Range header: 200 OK"),
    ]
    for (err, expected) in descriptionCases {
      XCTAssertEqual(LiteRTLMError.modelSync(err).errorDescription, expected)
    }
    XCTAssertNotEqual(
      LiteRTLMError.modelSync(.failedToPlanSync("a")),
      LiteRTLMError.modelSync(.failedToPlanSync("")))
  }
}
