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

/// Options configuring differential `.litertlm` model synchronization behavior.
///
/// Any property left as `nil` defers to the native LiteRT-LM ModelSync engine default.
public struct SyncOptions: Equatable, Hashable, Sendable {
  /// Change-ratio threshold in `[0.0, 1.0]` above which `ModelSync` falls back to a full download
  /// (`0.0` disables threshold-based fallback). If `nil`, uses the native engine default (`0.80`).
  public let fullDownloadThreshold: Double?

  public init(fullDownloadThreshold: Double? = nil) {
    self.fullDownloadThreshold = fullDownloadThreshold
  }
}

/// Callback invoked by `ModelSync` to fetch an inclusive byte range `[startByte, endByte]` and pass
/// received chunks into `writeChunk` (valid only for the duration of the callback).
public typealias RangeFetcher = (
  _ startByte: UInt64,
  _ endByte: UInt64,
  _ writeChunk: (Data) -> Bool
) throws -> Void

/// Represents a computed synchronization plan between a local model and a remote model.
public struct SyncPlan: Equatable, Hashable, Sendable, CustomStringConvertible {
  /// `true` if the local model is already completely up to date with the remote model.
  public let isUpToDate: Bool
  /// Total number of bytes required to download over the network.
  public let bytesToDownload: UInt64
  /// Total number of section bytes to reuse from the local model.
  public let bytesToReuse: UInt64
  /// Total size of the remote model in bytes.
  public let totalRemoteSize: UInt64

  private let formattedSummary: String

  internal init(cPlan handle: OpaquePointer) throws {
    let makeErr: (String) -> LiteRTLMError = { .modelSync(.failedToPlanSync($0)) }
    self.isUpToDate = try LiteRTLMError.get(
      false, "litert_lm_model_sync_plan_is_up_to_date", makeErr
    ) { litert_lm_model_sync_plan_is_up_to_date(handle, $0) }
    self.bytesToDownload = try LiteRTLMError.get(
      0 as UInt64, "litert_lm_model_sync_plan_get_bytes_to_download", makeErr
    ) { litert_lm_model_sync_plan_get_bytes_to_download(handle, $0) }
    self.bytesToReuse = try LiteRTLMError.get(
      0 as UInt64, "litert_lm_model_sync_plan_get_bytes_to_reuse", makeErr
    ) { litert_lm_model_sync_plan_get_bytes_to_reuse(handle, $0) }
    self.totalRemoteSize = try LiteRTLMError.get(
      0 as UInt64, "litert_lm_model_sync_plan_get_total_remote_size", makeErr
    ) { litert_lm_model_sync_plan_get_total_remote_size(handle, $0) }
    let cStr = try LiteRTLMError.get(
      nil as UnsafePointer<CChar>?, "litert_lm_model_sync_plan_format", makeErr
    ) { litert_lm_model_sync_plan_format(handle, $0) }
    self.formattedSummary = cStr.map { String(cString: $0) } ?? ""
  }

  /// Returns a human-readable formatted summary table of the sync plan.
  public func format() -> String { formattedSummary }

  public var description: String { formattedSummary }
}

private final class RangeFetcherContext {
  let fetcher: RangeFetcher
  init(fetcher: @escaping RangeFetcher) { self.fetcher = fetcher }
}

private func cRangeFetcherCallback(
  offset: UInt64,
  length: UInt64,
  writer: OpaquePointer?,
  userData: UnsafeMutableRawPointer?
) -> LiteRtLmStatusCode {
  if length == 0 { return kLiteRtLmStatusOk }
  guard let writer, let userData else { return kLiteRtLmStatusInvalidArgument }
  let (endByte, overflow) = offset.addingReportingOverflow(length - 1)
  if overflow {
    _ = "Requested byte range overflows UInt64.".withCString {
      litert_lm_model_sync_range_writer_set_error(writer, $0)
    }
    return kLiteRtLmStatusOutOfRange
  }
  let context = Unmanaged<RangeFetcherContext>.fromOpaque(userData).takeUnretainedValue()
  var writeFailed = false

  do {
    try context.fetcher(offset, endByte) { chunk in
      if chunk.isEmpty { return true }
      let status = chunk.withUnsafeBytes {
        litert_lm_model_sync_range_writer_write(writer, $0.baseAddress, chunk.count)
      }
      if status != kLiteRtLmStatusOk {
        writeFailed = true
        return false
      }
      return true
    }
    if writeFailed {
      _ = "Failed to write fetched range chunk.".withCString {
        litert_lm_model_sync_range_writer_set_error(writer, $0)
      }
      return kLiteRtLmStatusDataLoss
    }
    return kLiteRtLmStatusOk
  } catch {
    _ = error.localizedDescription.withCString {
      litert_lm_model_sync_range_writer_set_error(writer, $0)
    }
    return writeFailed ? kLiteRtLmStatusDataLoss : ModelSync.errorToStatusCode(error)
  }
}

private struct HTTPOrigin: Equatable {
  let scheme: String
  let host: String
  let port: Int

  init?(url: URL) {
    guard let components = URLComponents(url: url, resolvingAgainstBaseURL: true),
      let scheme = components.scheme?.lowercased(), scheme == "http" || scheme == "https",
      let host = components.host?.lowercased(), !host.isEmpty
    else { return nil }
    self.scheme = scheme
    self.host = host
    self.port = components.port ?? (scheme == "http" ? 80 : 443)
  }
}

/// Streams HTTP range responses directly into `writeChunk` with constant memory usage, validating
/// redirect schemes and stripping credentials across origins.
private final class StreamingRangeSessionDelegate: NSObject, URLSessionDataDelegate,
  @unchecked Sendable
{
  private static let reservedHeaders: Set<String> = [
    "range", "accept-encoding",
  ]
  private static let credentialHeaders: Set<String> = [
    "authorization", "cookie", "proxy-authorization",
  ]

  private let originalURLString: String
  private let initialOrigin: HTTPOrigin
  private let callerHeaders: [String: String]
  private let startByte: UInt64
  private let endByte: UInt64
  private let expectedBytes: UInt64
  private var writeChunk: ((Data) -> Bool)?
  private let semaphore = DispatchSemaphore(value: 0)

  private var crossOriginRedirected = false
  private var didReceiveResponse = false
  private var expectedContentLength: Int64 = -1
  private var totalBytesRead: UInt64 = 0
  private var failureError: Error?

  init(
    originalURLString: String,
    initialOrigin: HTTPOrigin,
    callerHeaders: [String: String],
    startByte: UInt64,
    endByte: UInt64,
    expectedBytes: UInt64,
    writeChunk: @escaping (Data) -> Bool
  ) {
    self.originalURLString = originalURLString
    self.initialOrigin = initialOrigin
    self.callerHeaders = callerHeaders
    self.startByte = startByte
    self.endByte = endByte
    self.expectedBytes = expectedBytes
    self.writeChunk = writeChunk
  }

  func waitAndReturnError() -> Error? {
    semaphore.wait()
    return failureError
  }

  private func recordFailure(_ error: Error) {
    if failureError == nil { failureError = error }
  }

  private func isBlockedHeader(_ name: String) -> Bool {
    let lower = name.lowercased()
    return Self.reservedHeaders.contains(lower)
      || (crossOriginRedirected && Self.credentialHeaders.contains(lower))
  }

  func applyHeaders(to request: inout URLRequest) {
    for key in request.allHTTPHeaderFields?.keys ?? [:].keys where isBlockedHeader(key) {
      request.setValue(nil, forHTTPHeaderField: key)
    }
    for (key, value) in callerHeaders where !isBlockedHeader(key) {
      request.setValue(value, forHTTPHeaderField: key)
    }
    request.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
    request.setValue("bytes=\(startByte)-\(endByte)", forHTTPHeaderField: "Range")
  }

  func urlSession(
    _ session: URLSession,
    task: URLSessionTask,
    willPerformHTTPRedirection response: HTTPURLResponse,
    newRequest request: URLRequest,
    completionHandler: @escaping (URLRequest?) -> Void
  ) {
    guard let nextURL = request.url, let nextOrigin = HTTPOrigin(url: nextURL) else {
      recordFailure(
        LiteRTLMError.modelSync(
          .invalidURL("Unsupported redirect URL: \(request.url?.absoluteString ?? "")")))
      completionHandler(nil)
      return
    }
    if nextOrigin != initialOrigin { crossOriginRedirected = true }
    var redirected = request
    redirected.httpMethod = "GET"
    redirected.cachePolicy = .reloadIgnoringLocalCacheData
    applyHeaders(to: &redirected)
    completionHandler(redirected)
  }

  private func validateResponse(_ response: URLResponse) throws -> Int64 {
    guard let httpResponse = response as? HTTPURLResponse else {
      throw URLError(.badServerResponse)
    }
    let status = httpResponse.statusCode
    guard (200...299).contains(status) else {
      let reason = HTTPURLResponse.localizedString(forStatusCode: status)
      throw LiteRTLMError.modelSync(
        .httpStatusError(statusCode: status, message: "\(reason) for \(originalURLString)"))
    }
    if startByte > 0 && status == 200 {
      throw LiteRTLMError.modelSync(
        .rangeHeaderIgnored("Server returned HTTP 200 OK for \(originalURLString)"))
    }
    let contentLength = httpResponse.expectedContentLength
    if contentLength >= 0 && UInt64(contentLength) > expectedBytes {
      throw LiteRTLMError.modelSync(
        .rangeHeaderIgnored(
          "Content-Length \(contentLength) > \(expectedBytes) for \(originalURLString)"))
    }
    return contentLength
  }

  func urlSession(
    _ session: URLSession,
    dataTask: URLSessionDataTask,
    didReceive response: URLResponse,
    completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
  ) {
    didReceiveResponse = true
    guard failureError == nil else {
      completionHandler(.cancel)
      return
    }
    do {
      expectedContentLength = try validateResponse(response)
      completionHandler(.allow)
    } catch {
      recordFailure(error)
      completionHandler(.cancel)
    }
  }

  func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
    guard failureError == nil, let writer = writeChunk, !data.isEmpty else { return }
    let (newTotal, overflow) = totalBytesRead.addingReportingOverflow(UInt64(data.count))
    if overflow || newTotal > expectedBytes {
      recordFailure(
        LiteRTLMError.modelSync(
          .rangeHeaderIgnored("Response exceeded \(expectedBytes) bytes for \(originalURLString)")))
      dataTask.cancel()
      return
    }
    totalBytesRead = newTotal
    if !autoreleasepool(invoking: { writer(data) }) {
      recordFailure(POSIXError(.EIO))
      dataTask.cancel()
    }
  }

  func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
    writeChunk = nil
    if failureError == nil {
      if let error {
        recordFailure(error)
      } else if !didReceiveResponse {
        recordFailure(URLError(.badServerResponse))
      } else if expectedContentLength >= 0 && totalBytesRead < UInt64(expectedContentLength) {
        recordFailure(URLError(.networkConnectionLost))
      }
    }
  }

  func urlSession(_ session: URLSession, didBecomeInvalidWithError error: Error?) {
    writeChunk = nil
    if let error { recordFailure(error) }
    semaphore.signal()
  }
}

/// Differential model synchronization and caching API for `.litertlm` files.
///
/// All sync operations perform blocking disk and/or network I/O and should be invoked off the main
/// thread / `MainActor`.
public enum ModelSync {
  private static let defaultChunkSize = 64 * 1024
  public static let defaultTimeout: TimeInterval = 30.0

  private static func isHTTPURL(_ source: String) -> Bool {
    let lower = source.lowercased()
    return lower.hasPrefix("http://") || lower.hasPrefix("https://")
  }

  private static func parseValidatedHTTPURL(_ url: String) throws -> (URL, HTTPOrigin) {
    guard isHTTPURL(url),
      url.rangeOfCharacter(from: .whitespacesAndNewlines) == nil,
      url.rangeOfCharacter(from: .controlCharacters) == nil,
      let parsedURL = URL(string: url),
      let origin = HTTPOrigin(url: parsedURL)
    else {
      throw LiteRTLMError.modelSync(.invalidURL(url))
    }
    return (parsedURL, origin)
  }

  private static func validatedRangeLength(startByte: UInt64, endByte: UInt64) throws -> UInt64 {
    guard endByte >= startByte else {
      throw LiteRTLMError.modelSync(.invalidRange("\(startByte)-\(endByte)"))
    }
    let (length, overflow) = (endByte - startByte).addingReportingOverflow(1)
    guard !overflow else {
      throw LiteRTLMError.modelSync(
        .invalidRange("Range length overflows UInt64: \(startByte)-\(endByte)"))
    }
    return length
  }

  /// Creates a `RangeFetcher` reading inclusive byte ranges `[startByte, endByte]` from disk.
  public static func createFileRangeFetcher(path: String) -> RangeFetcher {
    let fileURL = URL(fileURLWithPath: path)
    return { startByte, endByte, writeChunk in
      var remaining = try validatedRangeLength(startByte: startByte, endByte: endByte)
      let handle = try FileHandle(forReadingFrom: fileURL)
      defer { try? handle.close() }
      try handle.seek(toOffset: startByte)
      while remaining > 0 {
        let toRead = Int(min(UInt64(defaultChunkSize), remaining))
        let chunkCount: Int = try autoreleasepool {
          guard let chunk = try handle.read(upToCount: toRead), !chunk.isEmpty else { return 0 }
          guard writeChunk(chunk) else { throw POSIXError(.EIO) }
          return chunk.count
        }
        if chunkCount == 0 { break }
        remaining -= UInt64(chunkCount)
      }
    }
  }

  /// Creates a `RangeFetcher` that streams inclusive byte ranges `[startByte, endByte]` over HTTP/S
  /// using `Range: bytes=start-end` requests with constant memory usage.
  ///
  /// Caller-supplied `Range` and `Accept-Encoding` headers are ignored. Credential headers
  /// (`Authorization`, `Cookie`, `Proxy-Authorization`) are stripped on cross-origin redirects.
  public static func createHTTPRangeFetcher(
    url: String,
    headers: [String: String] = [:],
    timeout: TimeInterval = defaultTimeout
  ) -> RangeFetcher {
    createHTTPRangeFetcher(url: url, headers: headers, timeout: timeout, protocolClasses: nil)
  }

  internal static func createHTTPRangeFetcher(
    url: String,
    headers: [String: String] = [:],
    timeout: TimeInterval = defaultTimeout,
    protocolClasses: [AnyClass]?
  ) -> RangeFetcher {
    return { startByte, endByte, writeChunk in
      let (parsedURL, initialOrigin) = try parseValidatedHTTPURL(url)
      guard timeout > 0 && timeout.isFinite else {
        throw LiteRTLMError.modelSync(.invalidArgument("timeout must be positive: \(timeout)"))
      }
      let expectedBytes = try validatedRangeLength(startByte: startByte, endByte: endByte)

      let sessionConfig = URLSessionConfiguration.ephemeral
      sessionConfig.requestCachePolicy = .reloadIgnoringLocalCacheData
      sessionConfig.httpShouldSetCookies = false
      sessionConfig.timeoutIntervalForRequest = timeout
      if let protocolClasses { sessionConfig.protocolClasses = protocolClasses }

      let delegateQueue = OperationQueue()
      delegateQueue.name = "com.google.litertlm.modelsync.http"
      delegateQueue.maxConcurrentOperationCount = 1

      try withoutActuallyEscaping(writeChunk) { escapingWriteChunk in
        let delegate = StreamingRangeSessionDelegate(
          originalURLString: url,
          initialOrigin: initialOrigin,
          callerHeaders: headers,
          startByte: startByte,
          endByte: endByte,
          expectedBytes: expectedBytes,
          writeChunk: escapingWriteChunk
        )
        var request = URLRequest(
          url: parsedURL, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: timeout)
        request.httpMethod = "GET"
        delegate.applyHeaders(to: &request)

        let urlSession = URLSession(
          configuration: sessionConfig, delegate: delegate, delegateQueue: delegateQueue)
        urlSession.dataTask(with: request).resume()
        urlSession.finishTasksAndInvalidate()
        if let error = delegate.waitAndReturnError() { throw error }
      }
    }
  }

  /// Creates a `RangeFetcher` from an HTTP/HTTPS URL or a local file path.
  public static func createRangeFetcher(
    source: String,
    headers: [String: String] = [:],
    timeout: TimeInterval = defaultTimeout
  ) -> RangeFetcher {
    isHTTPURL(source)
      ? createHTTPRangeFetcher(url: source, headers: headers, timeout: timeout)
      : createFileRangeFetcher(path: source)
  }

  /// Computes a `SyncPlan` comparing `localPath` against `remote` (`RangeFetcher`). Performs
  /// blocking I/O and should be invoked off the main thread.
  public static func planSync(
    localPath: String?,
    remote: RangeFetcher,
    options: SyncOptions? = nil
  ) throws -> SyncPlan {
    try withSyncContext(options: options, remote: remote) { cOpts, userData in
      let localStr = localPath ?? ""
      let handle = try LiteRTLMError.create(
        "litert_lm_model_sync_plan_create_from_file",
        { .modelSync(.failedToPlanSync($0)) }
      ) { outPlan in
        localStr.withCString { cLocal in
          litert_lm_model_sync_plan_create_from_file(
            cLocal, cRangeFetcherCallback, userData, cOpts, outPlan)
        }
      }
      defer { litert_lm_model_sync_plan_delete(handle) }
      return try SyncPlan(cPlan: handle)
    }
  }

  /// Computes a `SyncPlan` comparing `localPath` against a `remote` URL or local file path.
  /// Performs blocking I/O and should be invoked off the main thread.
  public static func planSync(
    localPath: String?,
    remote: String,
    options: SyncOptions? = nil,
    headers: [String: String] = [:],
    timeout: TimeInterval = defaultTimeout
  ) throws -> SyncPlan {
    try planSync(
      localPath: localPath,
      remote: createRangeFetcher(source: remote, headers: headers, timeout: timeout),
      options: options
    )
  }

  /// Synchronizes `localPath` with `remote` (`RangeFetcher`), writing the updated `.litertlm` file
  /// to `outputPath`. Performs blocking I/O and should be invoked off the main thread.
  public static func updateModel(
    localPath: String?,
    outputPath: String,
    remote: RangeFetcher,
    options: SyncOptions? = nil
  ) throws {
    try withSyncContext(options: options, remote: remote) { cOpts, userData in
      let localStr = localPath ?? ""
      let status = localStr.withCString { cLocal in
        outputPath.withCString { cOut in
          litert_lm_model_sync_update(cLocal, cOut, cRangeFetcherCallback, userData, cOpts)
        }
      }
      try LiteRTLMError.check(status, "litert_lm_model_sync_update") {
        .modelSync(.failedToUpdateModel($0))
      }
    }
  }

  /// Synchronizes `localPath` with a `remote` URL or local file path, writing the updated
  /// `.litertlm` file to `outputPath`. Performs blocking I/O and should be invoked off the main
  /// thread.
  public static func updateModel(
    localPath: String?,
    outputPath: String,
    remote: String,
    options: SyncOptions? = nil,
    headers: [String: String] = [:],
    timeout: TimeInterval = defaultTimeout
  ) throws {
    try updateModel(
      localPath: localPath,
      outputPath: outputPath,
      remote: createRangeFetcher(source: remote, headers: headers, timeout: timeout),
      options: options
    )
  }

  /// Synchronizes `modelID` inside `cacheDir` using `remote` (`RangeFetcher`) and returns the
  /// filesystem path of the ready-to-use `.litertlm` file. If the device is offline or encounters a
  /// transient network/5xx/timeout error and a valid cached model already exists, returns that
  /// cached path instead of throwing. Performs blocking I/O.
  public static func cacheSync(
    cacheDir: String,
    modelID: String,
    remote: RangeFetcher,
    options: SyncOptions? = nil
  ) throws -> String {
    try withSyncContext(options: options, remote: remote) { cOpts, userData in
      let makeErr: (String) -> LiteRTLMError = { .modelSync(.failedToCacheSync($0)) }
      let resultHandle = try LiteRTLMError.create("litert_lm_model_sync_cache_sync", makeErr) {
        outResult in
        cacheDir.withCString { cCacheDir in
          modelID.withCString { cModelID in
            litert_lm_model_sync_cache_sync(
              cCacheDir, cModelID, cRangeFetcherCallback, userData, cOpts, outResult)
          }
        }
      }
      defer { litert_lm_model_sync_result_delete(resultHandle) }
      let cPath = try LiteRTLMError.get(
        nil as UnsafePointer<CChar>?, "litert_lm_model_sync_result_get_cached_path", makeErr
      ) { litert_lm_model_sync_result_get_cached_path(resultHandle, $0) }
      guard let cPath else {
        throw makeErr(
          LiteRTLMError.nullOutputDetails("litert_lm_model_sync_result_get_cached_path", "path"))
      }
      return String(cString: cPath)
    }
  }

  /// Synchronizes `modelID` inside `cacheDir` using a `remote` URL or local file path and returns
  /// the filesystem path of the ready-to-use `.litertlm` file. If the device is offline or
  /// encounters a transient network/5xx/timeout error and a valid cached model already exists,
  /// returns that cached path instead of throwing. Performs blocking I/O.
  public static func cacheSync(
    cacheDir: String,
    modelID: String,
    remote: String,
    options: SyncOptions? = nil,
    headers: [String: String] = [:],
    timeout: TimeInterval = defaultTimeout
  ) throws -> String {
    try cacheSync(
      cacheDir: cacheDir,
      modelID: modelID,
      remote: createRangeFetcher(source: remote, headers: headers, timeout: timeout),
      options: options
    )
  }

  fileprivate static func errorToStatusCode(_ error: Error) -> LiteRtLmStatusCode {
    if let litertError = error as? LiteRTLMError, case .modelSync(let syncError) = litertError {
      switch syncError {
      case .rangeHeaderIgnored: return kLiteRtLmStatusUnimplemented
      case .httpStatusError(let code, _):
        switch code {
        case 408: return kLiteRtLmStatusDeadlineExceeded
        case 416: return kLiteRtLmStatusOutOfRange
        case 500..<600: return kLiteRtLmStatusUnavailable
        default: return kLiteRtLmStatusUnknown
        }
      default: return kLiteRtLmStatusUnknown
      }
    }
    if let urlError = error as? URLError {
      switch urlError.code {
      case .timedOut: return kLiteRtLmStatusDeadlineExceeded
      case .notConnectedToInternet, .networkConnectionLost, .cannotFindHost, .cannotConnectToHost,
        .dnsLookupFailed, .internationalRoamingOff, .callIsActive, .dataNotAllowed,
        .resourceUnavailable, .badServerResponse, .cannotLoadFromNetwork:
        return kLiteRtLmStatusUnavailable
      default: return kLiteRtLmStatusUnknown
      }
    }
    return kLiteRtLmStatusUnknown
  }

  private static func withSyncContext<T>(
    options: SyncOptions?,
    remote: RangeFetcher,
    _ body: (OpaquePointer?, UnsafeMutableRawPointer) throws -> T
  ) throws -> T {
    try withCOptions(options) { cOpts in
      try withoutActuallyEscaping(remote) { escapingRemote in
        let context = RangeFetcherContext(fetcher: escapingRemote)
        let userData = Unmanaged.passUnretained(context).toOpaque()
        return try withExtendedLifetime(context) { try body(cOpts, userData) }
      }
    }
  }

  private static func withCOptions<T>(
    _ options: SyncOptions?,
    _ body: (OpaquePointer?) throws -> T
  ) throws -> T {
    guard let threshold = options?.fullDownloadThreshold else {
      return try body(nil)
    }
    let makeErr: (String) -> LiteRTLMError = { .modelSync(.failedToCreateOptions($0)) }
    let handle = try LiteRTLMError.create("litert_lm_model_sync_options_create", makeErr) {
      litert_lm_model_sync_options_create($0)
    }
    defer { litert_lm_model_sync_options_delete(handle) }
    try LiteRTLMError.check(
      litert_lm_model_sync_options_set_full_download_threshold(handle, threshold),
      "litert_lm_model_sync_options_set_full_download_threshold", makeErr)
    return try body(handle)
  }
}
