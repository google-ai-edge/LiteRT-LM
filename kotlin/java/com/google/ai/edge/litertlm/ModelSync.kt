/*
 * Copyright 2026 Google LLC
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

import java.io.File
import java.io.FileNotFoundException
import java.io.IOException
import java.io.RandomAccessFile
import java.io.UncheckedIOException
import java.net.HttpURLConnection
import java.net.MalformedURLException
import java.net.SocketTimeoutException
import java.net.URI
import java.net.URISyntaxException
import java.util.Locale
import javax.net.ssl.SSLHandshakeException
import javax.net.ssl.SSLKeyException
import javax.net.ssl.SSLPeerUnverifiedException
import javax.net.ssl.SSLProtocolException

/**
 * Options configuring differential model synchronization behavior.
 *
 * Any property left as `null` defers to the native LiteRT-LM ModelSync engine default.
 *
 * @property fullDownloadThreshold Change-ratio threshold in `[0.0, 1.0]` above which ModelSync
 *   falls back to a full download (`0.0` disables fallback; `null` → `0.80`).
 */
class SyncOptions @JvmOverloads constructor(val fullDownloadThreshold: Double? = null) {
  override fun equals(other: Any?): Boolean {
    if (this === other) return true
    if (other !is SyncOptions) return false
    return fullDownloadThreshold == other.fullDownloadThreshold
  }

  override fun hashCode(): Int = fullDownloadThreshold.hashCode()

  override fun toString(): String = "SyncOptions(fullDownloadThreshold=$fullDownloadThreshold)"
}

/**
 * Writer passed to a [RangeFetcher] to stream fetched byte chunks into the native sync engine.
 * Valid only for the duration of the enclosing [RangeFetcher.fetch] invocation.
 */
fun interface RangeWriter {
  /**
   * Writes `[offset, offset + length)` from [data] into the sync engine.
   *
   * @return `true` if accepted, `false` if writing failed.
   * @throws IllegalStateException if invoked after [RangeFetcher.fetch] returns.
   * @throws IndexOutOfBoundsException if `[offset, offset + length)` is out of bounds for [data].
   */
  @Suppress("KotlinArray") // Streams raw byte chunks to JNI without per-byte boxing.
  fun write(data: ByteArray, offset: Int, length: Int): Boolean

  /** Convenience overload that writes the entire [data] array. */
  @Suppress("KotlinArray") // Streams raw byte chunks to JNI without per-byte boxing.
  fun write(data: ByteArray): Boolean = write(data, 0, data.size)
}

/** Callback fetching an inclusive byte range `[startByte, endByte]` and streaming into [writer]. */
fun interface RangeFetcher {
  @Throws(IOException::class) fun fetch(startByte: Long, endByte: Long, writer: RangeWriter)
}

/** Exception thrown when an HTTP range response returns a non-success status code. */
class HttpRangeStatusException(val statusCode: Int, message: String) : IOException(message)

/** Represents a computed differential synchronization plan between a local and remote model. */
class SyncPlan(
  val isUpToDate: Boolean,
  val bytesToDownload: Long,
  val bytesToReuse: Long,
  val totalRemoteSize: Long,
  private val formattedSummary: String,
) {
  /** Returns a human-readable formatted summary table of the sync plan. */
  fun format(): String = formattedSummary

  override fun equals(other: Any?): Boolean {
    if (this === other) return true
    if (other !is SyncPlan) return false
    return isUpToDate == other.isUpToDate &&
      bytesToDownload == other.bytesToDownload &&
      bytesToReuse == other.bytesToReuse &&
      totalRemoteSize == other.totalRemoteSize &&
      formattedSummary == other.formattedSummary
  }

  override fun hashCode(): Int {
    var result = isUpToDate.hashCode()
    result = 31 * result + bytesToDownload.hashCode()
    result = 31 * result + bytesToReuse.hashCode()
    result = 31 * result + totalRemoteSize.hashCode()
    result = 31 * result + formattedSummary.hashCode()
    return result
  }

  override fun toString(): String = formattedSummary
}

/**
 * Differential model synchronization and caching API for `.litertlm` files.
 *
 * All sync operations perform blocking disk and/or network I/O and should be invoked off the main
 * UI thread (for example, on `Dispatchers.IO`).
 */
object ModelSync {
  private const val STATUS_OK = 0
  private const val STATUS_UNKNOWN = 2
  private const val STATUS_DEADLINE_EXCEEDED = 4
  private const val STATUS_OUT_OF_RANGE = 11
  private const val STATUS_UNIMPLEMENTED = 12
  private const val STATUS_UNAVAILABLE = 14
  private const val STATUS_DATA_LOSS = 15

  private const val DEFAULT_CHUNK_SIZE = 64 * 1024
  private const val DEFAULT_TIMEOUT_MS = 30_000
  private const val MAX_REDIRECTS = 10

  private val CREDENTIAL_HEADERS = setOf("authorization", "cookie", "proxy-authorization")
  private val REDIRECT_STATUS_CODES = setOf(301, 302, 303, 307, 308)

  private data class Origin(val scheme: String, val host: String, val port: Int)

  private fun isHttpUrl(source: String): Boolean =
    source.startsWith("http://", ignoreCase = true) ||
      source.startsWith("https://", ignoreCase = true)

  /** Strips userinfo, query parameters, and fragments before logging or throwing URL errors. */
  private fun sanitizeUrl(raw: String): String {
    try {
      val uri = URI(raw)
      val host = uri.host
      if (host != null) {
        val port = if (uri.port != -1) ":${uri.port}" else ""
        val prefix = uri.scheme?.let { "$it://" } ?: "//"
        return "$prefix$host$port${uri.rawPath.orEmpty()}"
      }
    } catch (_: URISyntaxException) {
      // Fall through to string-based sanitization for malformed URLs.
    }
    val noQuery = raw.substringBefore('?').substringBefore('#')
    val schemeEnd = noQuery.indexOf("://")
    val authorityStart =
      when {
        schemeEnd >= 0 -> schemeEnd + 3
        noQuery.startsWith("//") -> 2
        else -> return noQuery
      }
    val pathStart = noQuery.indexOf('/', authorityStart).let { if (it < 0) noQuery.length else it }
    val atIndex = noQuery.lastIndexOf('@', pathStart - 1)
    return if (atIndex >= authorityStart) {
      noQuery.substring(0, authorityStart) + noQuery.substring(atIndex + 1)
    } else {
      noQuery
    }
  }

  private fun originOf(uri: URI): Origin? {
    val scheme = uri.scheme?.lowercase(Locale.ROOT) ?: return null
    val host = uri.host?.lowercase(Locale.ROOT)?.takeIf { it.isNotEmpty() } ?: return null
    val port =
      when {
        uri.port != -1 -> uri.port
        scheme == "http" -> 80
        scheme == "https" -> 443
        else -> return null
      }
    return Origin(scheme, host, port)
  }

  private fun resolveRedirectUri(currentUri: URI, location: String): URI {
    val resolvedUri =
      try {
        currentUri.resolve(location)
      } catch (_: IllegalArgumentException) {
        @Suppress("UnusedException") // Omit cause to avoid leaking unsanitized redirect URLs.
        throw IllegalArgumentException("Invalid redirect URL: ${sanitizeUrl(location)}")
      }
    val nextUrl = resolvedUri.toString()
    val safeNext = sanitizeUrl(nextUrl)
    require(isHttpUrl(nextUrl)) { "Unsupported redirect URL scheme: $safeNext" }
    val nextOrigin =
      originOf(resolvedUri) ?: throw IllegalArgumentException("Invalid redirect URL: $safeNext")
    if (currentUri.scheme.equals("https", ignoreCase = true) && nextOrigin.scheme != "https") {
      throw IllegalArgumentException("HTTPS-to-HTTP redirect downgrade is not allowed: $safeNext")
    }
    return resolvedUri
  }

  private fun validatedRangeLength(startByte: Long, endByte: Long): Long {
    require(startByte >= 0 && endByte >= startByte) { "Invalid byte range: $startByte-$endByte" }
    val delta = endByte - startByte
    require(delta < Long.MAX_VALUE) { "Byte range length overflows Long: $startByte-$endByte" }
    return delta + 1L
  }

  private fun isValidHeaderName(name: String): Boolean =
    name.isNotEmpty() &&
      name.all { c -> c in 'a'..'z' || c in 'A'..'Z' || c in '0'..'9' || c in "!#\$%&'*+-.^_`|~" }

  private fun isValidHeaderValue(value: String): Boolean = value.all { c ->
    c in '\u0020'..'\u007E'
  }

  private fun validateHeaders(headers: Map<String, String>) {
    for ((name, value) in headers) {
      require(isValidHeaderName(name)) { "Invalid HTTP header name." }
      require(isValidHeaderValue(value)) { "Invalid HTTP header value for '$name'." }
    }
  }

  /** Creates a [RangeFetcher] reading inclusive byte ranges `[startByte, endByte]` from disk. */
  @JvmStatic
  fun createFileRangeFetcher(path: String): RangeFetcher {
    val file = File(path).absoluteFile
    return RangeFetcher { startByte, endByte, writer ->
      var remaining = validatedRangeLength(startByte, endByte)
      RandomAccessFile(file, "r").use { raf ->
        raf.seek(startByte)
        val buffer = ByteArray(DEFAULT_CHUNK_SIZE)
        while (remaining > 0) {
          val read = raf.read(buffer, 0, minOf(buffer.size.toLong(), remaining).toInt())
          if (read <= 0) break
          if (!writer.write(buffer, 0, read)) {
            throw IOException("RangeWriter.write returned false during file range fetch")
          }
          remaining -= read
        }
      }
    }
  }

  /**
   * Creates a [RangeFetcher] that fetches inclusive byte ranges `[startByte, endByte]` over HTTP/S
   * using `Range: bytes=start-end` requests.
   *
   * Caller-supplied `Range` and `Accept-Encoding` headers are ignored. Credential headers
   * (`Authorization`, `Cookie`, `Proxy-Authorization`) are stripped on cross-origin redirects, and
   * HTTPS-to-HTTP redirect downgrades are rejected.
   */
  @JvmStatic
  @JvmOverloads
  fun createHttpRangeFetcher(
    url: String,
    headers: Map<String, String> = emptyMap(),
    timeoutMs: Int = DEFAULT_TIMEOUT_MS,
  ): RangeFetcher {
    val headersCopy = headers.toMap()
    return RangeFetcher { startByte, endByte, writer ->
      val safeUrl = sanitizeUrl(url)
      require(isHttpUrl(url)) { "Invalid HTTP URL: $safeUrl" }
      require(timeoutMs > 0) { "timeoutMs must be positive: $timeoutMs" }
      validateHeaders(headersCopy)
      val expectedBytes = validatedRangeLength(startByte, endByte)

      var targetUri =
        try {
          URI(url)
        } catch (_: URISyntaxException) {
          @Suppress("UnusedException") // Omit cause to avoid leaking unsanitized URL credentials.
          throw IllegalArgumentException("Invalid HTTP URL: $safeUrl")
        }
      val initialOrigin =
        originOf(targetUri) ?: throw IllegalArgumentException("Invalid HTTP URL: $safeUrl")
      var crossOriginRedirected = false
      var redirects = 0
      var connection: HttpURLConnection? = null

      try {
        while (true) {
          val conn =
            (targetUri.toURL().openConnection() as? HttpURLConnection)
              ?: throw IllegalArgumentException(
                "Unsupported URL connection for ${sanitizeUrl(targetUri.toString())}"
              )
          connection = conn
          conn.instanceFollowRedirects = false
          conn.connectTimeout = timeoutMs
          conn.readTimeout = timeoutMs
          conn.requestMethod = "GET"
          for ((k, v) in headersCopy) {
            val lower = k.lowercase(Locale.ROOT)
            if (lower == "range" || lower == "accept-encoding") continue
            if (crossOriginRedirected && lower in CREDENTIAL_HEADERS) continue
            try {
              conn.setRequestProperty(k, v)
            } catch (_: IllegalArgumentException) {
              @Suppress("UnusedException") // Omit cause to avoid leaking raw header values.
              throw IllegalArgumentException("Invalid HTTP header value for '$k'.")
            }
          }
          conn.setRequestProperty("Accept-Encoding", "identity")
          conn.setRequestProperty("Range", "bytes=$startByte-$endByte")

          val status = conn.responseCode
          if (status in REDIRECT_STATUS_CODES) {
            val location =
              conn.getHeaderField("Location")
                ?: throw HttpRangeStatusException(status, "Redirect missing Location header")
            conn.disconnect()
            connection = null
            val resolvedUri = resolveRedirectUri(targetUri, location)
            if (originOf(resolvedUri) != initialOrigin) crossOriginRedirected = true
            if (++redirects > MAX_REDIRECTS) {
              throw IOException("Too many redirects ($redirects) for $safeUrl")
            }
            targetUri = resolvedUri
            continue
          }

          if (status !in 200..299) {
            throw HttpRangeStatusException(
              status,
              "HTTP $status (${conn.responseMessage ?: ""}) for $safeUrl",
            )
          }
          if (startByte > 0 && status == HttpURLConnection.HTTP_OK) {
            throw UnsupportedOperationException(
              "Server ignored Range header (returned HTTP 200 OK) for $safeUrl"
            )
          }
          val contentLength = conn.getHeaderField("Content-Length")?.trim()?.toLongOrNull() ?: -1L
          if (contentLength > expectedBytes) {
            throw UnsupportedOperationException(
              "Server ignored Range header (Content-Length $contentLength > $expectedBytes) for $safeUrl"
            )
          }

          conn.inputStream.use { input ->
            val buffer = ByteArray(DEFAULT_CHUNK_SIZE)
            var totalRead = 0L
            while (true) {
              val read = input.read(buffer)
              if (read < 0) break
              if (read == 0) continue
              totalRead += read
              if (totalRead > expectedBytes) {
                throw UnsupportedOperationException(
                  "Server ignored Range header (exceeded $expectedBytes bytes) for $safeUrl"
                )
              }
              if (!writer.write(buffer, 0, read)) {
                throw IOException("RangeWriter.write returned false during HTTP stream")
              }
            }
            if (contentLength >= 0 && totalRead < contentLength) {
              throw IOException(
                "HTTP response truncated: expected $contentLength, received $totalRead for $safeUrl"
              )
            }
          }
          break
        }
      } finally {
        connection?.disconnect()
      }
    }
  }

  /** Creates a [RangeFetcher] from either an HTTP/HTTPS URL or a local file path. */
  @JvmStatic
  @JvmOverloads
  fun createRangeFetcher(
    source: String,
    headers: Map<String, String> = emptyMap(),
    timeoutMs: Int = DEFAULT_TIMEOUT_MS,
  ): RangeFetcher =
    if (isHttpUrl(source)) {
      createHttpRangeFetcher(source, headers = headers, timeoutMs = timeoutMs)
    } else {
      createFileRangeFetcher(source)
    }

  /** Computes a [SyncPlan] comparing [localPath] against [remote]. Performs blocking I/O. */
  @JvmStatic
  @JvmOverloads
  fun planSync(localPath: String?, remote: RangeFetcher, options: SyncOptions? = null): SyncPlan =
    LiteRtLmJni.nativeCreateModelSyncPlan(
      localPath ?: "",
      wrapRangeFetcher(remote),
      options?.fullDownloadThreshold,
    )

  /** Computes a [SyncPlan] comparing [localPath] against a URL or file path. Blocking I/O. */
  @JvmStatic
  @JvmOverloads
  fun planSync(
    localPath: String?,
    remote: String,
    options: SyncOptions? = null,
    headers: Map<String, String> = emptyMap(),
    timeoutMs: Int = DEFAULT_TIMEOUT_MS,
  ): SyncPlan =
    planSync(
      localPath,
      createRangeFetcher(remote, headers = headers, timeoutMs = timeoutMs),
      options,
    )

  /** Synchronizes [localPath] with [remote], writing the result to [outputPath]. Blocking I/O. */
  @JvmStatic
  @JvmOverloads
  fun updateModel(
    localPath: String?,
    outputPath: String,
    remote: RangeFetcher,
    options: SyncOptions? = null,
  ) {
    LiteRtLmJni.nativeModelSyncUpdate(
      localPath ?: "",
      outputPath,
      wrapRangeFetcher(remote),
      options?.fullDownloadThreshold,
    )
  }

  /** Synchronizes [localPath] with a URL or file path into [outputPath]. Blocking I/O. */
  @JvmStatic
  @JvmOverloads
  fun updateModel(
    localPath: String?,
    outputPath: String,
    remote: String,
    options: SyncOptions? = null,
    headers: Map<String, String> = emptyMap(),
    timeoutMs: Int = DEFAULT_TIMEOUT_MS,
  ) {
    updateModel(
      localPath,
      outputPath,
      createRangeFetcher(remote, headers = headers, timeoutMs = timeoutMs),
      options,
    )
  }

  /**
   * Synchronizes [modelId] inside [cacheDir] using [remote] and returns its path. If the device is
   * offline or encounters a transient network/5xx/timeout error and a valid cached model already
   * exists, returns that cached path instead of throwing. Blocking I/O.
   */
  @JvmStatic
  @JvmOverloads
  fun cacheSync(
    cacheDir: String,
    modelId: String,
    remote: RangeFetcher,
    options: SyncOptions? = null,
  ): String =
    LiteRtLmJni.nativeModelSyncCacheSync(
      cacheDir,
      modelId,
      wrapRangeFetcher(remote),
      options?.fullDownloadThreshold,
    )

  /**
   * Synchronizes [modelId] inside [cacheDir] from a URL or file path. If the device is offline or
   * encounters a transient network/5xx/timeout error and a valid cached model already exists,
   * returns that cached path instead of throwing. Blocking I/O.
   */
  @JvmStatic
  @JvmOverloads
  fun cacheSync(
    cacheDir: String,
    modelId: String,
    remote: String,
    options: SyncOptions? = null,
    headers: Map<String, String> = emptyMap(),
    timeoutMs: Int = DEFAULT_TIMEOUT_MS,
  ): String =
    cacheSync(
      cacheDir,
      modelId,
      createRangeFetcher(remote, headers = headers, timeoutMs = timeoutMs),
      options,
    )

  private fun exceptionToStatusCode(exc: Throwable): Int {
    val target: Throwable = (exc as? UncheckedIOException)?.cause ?: exc
    return when (target) {
      is UnsupportedOperationException -> STATUS_UNIMPLEMENTED
      is SocketTimeoutException -> STATUS_DEADLINE_EXCEEDED
      is HttpRangeStatusException ->
        when (target.statusCode) {
          408 -> STATUS_DEADLINE_EXCEEDED
          416 -> STATUS_OUT_OF_RANGE
          in 500..599 -> STATUS_UNAVAILABLE
          else -> STATUS_UNKNOWN
        }
      is FileNotFoundException,
      is MalformedURLException,
      is SSLHandshakeException,
      is SSLPeerUnverifiedException,
      is SSLKeyException,
      is SSLProtocolException -> STATUS_UNKNOWN
      is IOException -> STATUS_UNAVAILABLE
      else -> STATUS_UNKNOWN
    }
  }

  private fun wrapRangeFetcher(fetcher: RangeFetcher): LiteRtLmJni.JniRangeFetcher =
    object : LiteRtLmJni.JniRangeFetcher {
      override fun fetch(offset: Long, length: Long, writerPointer: Long): Int {
        if (length == 0L) return STATUS_OK
        if (offset < 0L || length < 0L || offset > Long.MAX_VALUE - (length - 1L)) {
          LiteRtLmJni.nativeModelSyncRangeWriterSetError(
            writerPointer,
            "Byte range out of bounds: offset=$offset, length=$length",
          )
          return STATUS_OUT_OF_RANGE
        }
        val writerLock = Any()
        var writerActive = true
        var writeFailed = false
        val writer = RangeWriter { data, dataOffset, dataLength ->
          if (dataOffset < 0 || dataLength < 0 || dataOffset > data.size - dataLength) {
            throw IndexOutOfBoundsException(
              "Invalid slice: offset=$dataOffset, length=$dataLength, size=${data.size}"
            )
          }
          synchronized(writerLock) {
            check(writerActive) {
              "RangeWriter cannot be used after RangeFetcher.fetch() has returned."
            }
            val ok =
              LiteRtLmJni.nativeModelSyncRangeWriterWrite(
                writerPointer,
                data,
                dataOffset,
                dataLength,
              )
            if (!ok) writeFailed = true
            ok
          }
        }
        return try {
          fetcher.fetch(offset, offset + (length - 1L), writer)
          if (synchronized(writerLock) { writeFailed }) {
            LiteRtLmJni.nativeModelSyncRangeWriterSetError(
              writerPointer,
              "Failed to write fetched range chunk.",
            )
            STATUS_DATA_LOSS
          } else {
            STATUS_OK
          }
        } catch (e: Exception) {
          val failed = synchronized(writerLock) { writeFailed }
          LiteRtLmJni.nativeModelSyncRangeWriterSetError(
            writerPointer,
            e.message ?: e.javaClass.simpleName,
          )
          if (failed) STATUS_DATA_LOSS else exceptionToStatusCode(e)
        } finally {
          synchronized(writerLock) { writerActive = false }
        }
      }
    }
}
