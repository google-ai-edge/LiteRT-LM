/**
 * @license
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import {getCacheEnvironment} from './environment.js';
import {ModelCache} from './model_cache.js';
import {getLitertlmHeaderPrefixSize, type LitertlmSection} from './model_cache_wasm.js';
import {type ModelLayout, readModelLayout} from './model_layout.js';
import {ModelSource, redactUrlForLogging, resolveModelUrl} from './model_source.js';
import {createMonitoredStream} from './stream_helpers.js';

/**
 * Bytes requested for a model's header, which is usually much smaller. More
 * are requested if it isn't enough, and at least the module's header prefix
 * size (`getLitertlmHeaderPrefixSize()`).
 */
export const HEADER_FETCH_SIZE = 64 * 1024;

/** Most bytes yielded per chunk for buffered header bytes and zero padding. */
const SEGMENT_CHUNK_SIZE = 1 << 20;

/** A model being downloaded. */
export declare interface ModelDownload {
  /** The whole model file. */
  stream: ReadableStream<Uint8Array>;
  /** The model's size, if known. */
  size?: number;
}

/** A byte range of a model, `[start, end)`. */
declare interface ByteRange {
  start: number;
  end: number;
}

/** A part of a model's bytes, in the order they're streamed. */
type Segment =
  | {kind: 'bytes'; bytes: Uint8Array}
  | {kind: 'zeros'; size: number}
  | ({kind: 'cached'; blob: Blob} & ByteRange)
  | ({kind: 'network'} & ByteRange);

/** Thrown when a server ignores a range request after the first one. */
class RangeNotSupportedError extends Error {}

/**
 * Downloads a model as one stream, but reads the `.litertlm` sections that
 * `cache` has from it, and only downloads the rest.
 *
 * It first requests the model's header with a range request, then looks up
 * which sections are cached, and requests each run of missing sections with
 * one range request when the stream reaches it. If the server doesn't support
 * range requests, if the file isn't a valid `.litertlm` file, or if `cache`
 * can't look up sections, it downloads the whole file instead.
 */
export async function downloadModel(
  source: ModelSource,
  cache: ModelCache | undefined,
  signal: AbortSignal,
): Promise<ModelDownload> {
  if (!cache?.getSections) {
    return fromFullResponse(await fetchModel(source, signal), source);
  }
  const headerRange = {
    start: 0,
    end: Math.max(HEADER_FETCH_SIZE, await getLitertlmHeaderPrefixSize()),
  };
  const first = await fetchModel(source, signal, headerRange);
  if (first.status !== 206) {
    // The server ignored the range and is sending the whole file.
    return fromFullResponse(first, source);
  }

  let size: number;
  let layout: ModelLayout;
  try {
    let prefix: Uint8Array;
    ({size, bytes: prefix} = await readRange(first, headerRange, source.size));
    layout = await readModelLayout(async (minSize) => {
      if (prefix.length < minSize) {
        const range = {start: prefix.length, end: minSize};
        const response = await fetchModel(source, signal, range);
        if (response.status !== 206) {
          void response.body?.cancel().catch(() => {});
          throw new RangeNotSupportedError();
        }
        const {bytes} = await readRange(response, range, size);
        const combined = new Uint8Array(prefix.length + bytes.length);
        combined.set(prefix);
        combined.set(bytes, prefix.length);
        prefix = combined;
      }
      return prefix;
    }, size);
  } catch (e) {
    signal.throwIfAborted();
    if (!(e instanceof RangeNotSupportedError)) {
      console.warn(
        `Couldn't read the sections of ${redactUrlForLogging(source.url)}. ` +
          'Downloading all of it.',
        e,
      );
    }
    return fromFullResponse(await fetchModel(source, signal), source);
  }

  const cached = await getCachedSections(cache, layout.sections);
  signal.throwIfAborted();
  const segments = planSegments(layout, cached, size);
  const stream = streamSegments(
    segments,
    (range, rangeSignal) => fetchModel(source, rangeSignal, range),
    size,
    signal,
  );
  return {stream, size};
}

/**
 * Returns the cached sections, by SHA-256. Sections without a SHA-256 in the
 * header can't be looked up.
 */
async function getCachedSections(
  cache: ModelCache,
  sections: LitertlmSection[],
): Promise<Map<string, Blob>> {
  const sizes = new Map<string, number>();
  for (const section of sections) {
    if (section.sha256) {
      sizes.set(section.sha256, section.endOffset - section.beginOffset);
    }
  }
  if (sizes.size === 0) return new Map();
  try {
    return await cache.getSections!([...sizes.keys()]);
  } catch (e) {
    console.warn(`Failed to look up sections in the '${cache.name}' cache`, e);
    return new Map();
  }
}

/**
 * Plans how to stream a model: its header, then each section from the cache
 * or the network, with the padding between them. Runs of missing sections are
 * merged into one network range, including the padding between them.
 */
function planSegments(
  layout: ModelLayout,
  cached: Map<string, Blob>,
  size: number,
): Segment[] {
  const segments: Segment[] = [{kind: 'bytes', bytes: layout.header}];
  let position = layout.header.length;
  let network: ({kind: 'network'} & ByteRange) | undefined;
  for (const section of layout.sections) {
    const sectionSize = section.endOffset - section.beginOffset;
    if (sectionSize === 0) continue;
    const candidate = section.sha256 ? cached.get(section.sha256) : undefined;
    const blob = candidate?.size === sectionSize ? candidate : undefined;
    if (blob) {
      network = undefined;
      if (section.beginOffset > position) {
        segments.push({kind: 'zeros', size: section.beginOffset - position});
      }
      segments.push({
        kind: 'cached',
        blob,
        start: section.beginOffset,
        end: section.endOffset,
      });
    } else if (network) {
      network.end = section.endOffset;
    } else {
      if (section.beginOffset > position) {
        segments.push({kind: 'zeros', size: section.beginOffset - position});
      }
      network = {
        kind: 'network',
        start: section.beginOffset,
        end: section.endOffset,
      };
      segments.push(network);
    }
    position = section.endOffset;
  }
  if (size > position) {
    segments.push({kind: 'zeros', size: size - position});
  }
  return segments;
}

/**
 * Streams the planned segments. A network range is requested when the stream
 * reaches it. If the server ignores a range request, the rest of the model is
 * read from its response instead.
 */
function streamSegments(
  segments: Segment[],
  fetchRange: (range: ByteRange, signal: AbortSignal) => Promise<Response>,
  size: number,
  signal: AbortSignal,
): ReadableStream<Uint8Array> {
  const rangeController = new AbortController();
  let stopped = false;
  let activeReader: ReadableStreamDefaultReader<Uint8Array> | undefined;
  let streamController!: ReadableStreamDefaultController<Uint8Array>;

  const stopActive = (reason: unknown) => {
    rangeController.abort(reason);
    const reader = activeReader;
    activeReader = undefined;
    return reader?.cancel(reason).catch(() => {});
  };

  const onAbort = () => {
    if (stopped) return;
    stopped = true;
    stopListening();
    streamController.error(signal.reason);
    void stopActive(signal.reason);
    void chunks.return(undefined).catch(() => {});
  };

  const stopListening = () => {
    signal.removeEventListener('abort', onAbort);
  };

  async function* readActiveStream(
    stream: ReadableStream<Uint8Array>,
  ): AsyncGenerator<Uint8Array> {
    if (stopped) {
      void stream.cancel().catch(() => {});
      return;
    }
    const reader = stream.getReader();
    activeReader = reader;
    let done = false;
    try {
      while (!stopped) {
        const result = await reader.read();
        if (result.done || stopped) {
          done = result.done;
          return;
        }
        yield result.value;
      }
    } finally {
      if (activeReader === reader) activeReader = undefined;
      if (!done) void reader.cancel().catch(() => {});
    }
  }

  async function* streamNetworkRange(
    range: ByteRange,
  ): AsyncGenerator<Uint8Array, boolean> {
    if (stopped) return true;
    const response = await fetchRange(range, rangeController.signal);
    if (stopped) {
      void response.body?.cancel().catch(() => {});
      return true;
    }
    if (response.status !== 206) {
      // The whole file. Skip to the range, and read the rest from it.
      yield* readActiveStream(
        createMonitoredStream(skip(response.body!, range.start), {
          expectedSize: size - range.start,
        }).stream,
      );
      return true;
    }
    const length = range.end - range.start;
    try {
      checkContentRange(response, range, size);
    } catch (e) {
      void response.body?.cancel().catch(() => {});
      throw e;
    }
    yield* readActiveStream(
      createMonitoredStream(response.body!, {expectedSize: length}).stream,
    );
    return false;
  }

  async function* generate(): AsyncGenerator<Uint8Array> {
    try {
      for (const segment of segments) {
        if (stopped) return;
        switch (segment.kind) {
          case 'bytes':
            for (
              let offset = 0;
              offset < segment.bytes.length;
              offset += SEGMENT_CHUNK_SIZE
            ) {
              if (stopped) return;
              yield segment.bytes.subarray(
                offset,
                Math.min(offset + SEGMENT_CHUNK_SIZE, segment.bytes.length),
              );
            }
            break;
          case 'zeros':
            for (
              let left = segment.size;
              left > 0;
              left -= SEGMENT_CHUNK_SIZE
            ) {
              if (stopped) return;
              yield new Uint8Array(Math.min(left, SEGMENT_CHUNK_SIZE));
            }
            break;
          case 'cached': {
            const length = segment.end - segment.start;
            let read = 0;
            try {
              const monitored = createMonitoredStream(segment.blob.stream(), {
                expectedSize: length,
              }).stream;
              for await (const chunk of readActiveStream(monitored)) {
                read += chunk.byteLength;
                yield chunk;
              }
            } catch (e) {
              if (stopped) return;
              if (read >= length) throw e;
              console.warn(
                `Cached section (${segment.start}-${segment.end}) could not ` +
                  'be read; downloading the remaining bytes instead.',
                e,
              );
              const fallbackRange = {
                start: segment.start + read,
                end: segment.end,
              };
              if (yield* streamNetworkRange(fallbackRange)) return;
            }
            break;
          }
          case 'network':
            if (yield* streamNetworkRange(segment)) return;
            break;
          default:
            throw new Error('Unknown segment');
        }
      }
    } finally {
      stopListening();
    }
  }

  const chunks = generate();
  return new ReadableStream<Uint8Array>(
    {
      start(c) {
        streamController = c;
        if (signal.aborted) {
          onAbort();
        } else {
          signal.addEventListener('abort', onAbort, {once: true});
        }
      },
      async pull(c) {
        if (stopped) return;
        let result: IteratorResult<Uint8Array>;
        try {
          result = await chunks.next();
        } catch (e) {
          if (stopped) return;
          throw e;
        }
        if (stopped) return;
        if (result.done) {
          stopped = true;
          c.close();
        } else {
          c.enqueue(result.value);
        }
      },
      async cancel(reason) {
        if (stopped) return;
        stopped = true;
        stopListening();
        await stopActive(reason);
        await chunks.return(undefined).catch(() => {});
      },
    },
    {highWaterMark: 0},
  );
}

/** Returns `stream` without its first `count` bytes. */
function skip(
  stream: ReadableStream<Uint8Array>,
  count: number,
): ReadableStream<Uint8Array> {
  let left = count;
  return stream.pipeThrough(
    new TransformStream<Uint8Array, Uint8Array>({
      transform(chunk, controller) {
        if (left >= chunk.length) {
          left -= chunk.length;
          return;
        }
        controller.enqueue(chunk.subarray(left));
        left = 0;
      },
    }),
  );
}

/**
 * Fetches a model, or a range of it. Throws if the response isn't a success.
 */
export async function fetchModel(
  source: ModelSource,
  signal: AbortSignal,
  range?: ByteRange,
): Promise<Response> {
  const url = resolveModelUrl(source.url);
  const headers: Record<string, string> = {};
  if (source.accessToken) {
    headers['Authorization'] = `Bearer ${source.accessToken}`;
  }
  if (range) {
    headers['Range'] = `bytes=${range.start}-${range.end - 1}`;
  }
  const response = await getCacheEnvironment().fetch(url, {
    signal,
    credentials: 'same-origin',
    headers,
  });
  if (!response.ok || !response.body) {
    void response.body?.cancel().catch(() => {});
    throw new Error(
      `Failed to fetch model file from ${redactUrlForLogging(url)}: ` +
        `${response.status} ${response.statusText}`,
    );
  }
  return response;
}

/** Returns a download of the whole model from a full response. */
function fromFullResponse(
  response: Response,
  source: ModelSource,
): ModelDownload {
  const size = source.size ?? getContentLength(response);
  return size === undefined
    ? {stream: response.body!}
    : {stream: response.body!, size};
}

/**
 * Reads the body of a response to a range request. Returns the bytes and the
 * file's size, from `Content-Range` or `knownSize`.
 *
 * @throws If the range or size doesn't match what was asked for, or if the
 *     file's size isn't known.
 */
async function readRange(
  response: Response,
  range: ByteRange,
  knownSize: number | undefined,
): Promise<{bytes: Uint8Array; size: number}> {
  let size: number;
  try {
    size = checkContentRange(response, range, knownSize);
  } catch (e) {
    void response.body?.cancel().catch(() => {});
    throw e;
  }
  const expected = Math.min(range.end, size) - range.start;
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (bytes.length !== expected) {
    throw new Error(
      `Expected ${expected} bytes from a range request, got ${bytes.length}`,
    );
  }
  return {bytes, size};
}

/**
 * Checks a range response's `Content-Range` header against the requested
 * range and the file's size, if known. Returns the file's size.
 *
 * Cross-origin responses only expose `Content-Range` if the server allows it,
 * so it may be missing. Then the size must be known.
 */
function checkContentRange(
  response: Response,
  range: ByteRange,
  knownSize: number | undefined,
): number {
  const header = response.headers.get('Content-Range');
  if (header === null) {
    if (knownSize === undefined) {
      throw new Error("The model's size is unknown");
    }
    return knownSize;
  }
  const match = /^bytes (\d+)-(\d+)\/(\d+)$/.exec(header.trim());
  const start = match ? Number(match[1]) : NaN;
  const end = match ? Number(match[2]) : NaN;
  const size = match ? Number(match[3]) : NaN;
  if (
    !match ||
    !Number.isSafeInteger(size) ||
    start > end ||
    start !== range.start ||
    end !== Math.min(range.end, size) - 1 ||
    (knownSize !== undefined && size !== knownSize)
  ) {
    throw new Error(
      `Unexpected Content-Range '${header}' for bytes ${range.start} to ` +
        `${range.end - 1}` +
        (knownSize === undefined ? '' : ` of a ${knownSize} byte file`),
    );
  }
  return size;
}

/**
 * Returns the size of a response's body from its Content-Length header, or
 * undefined if it's unknown.
 */
export function getContentLength(response: Response): number | undefined {
  const encoding = response.headers.get('Content-Encoding');
  if (encoding !== null && encoding !== 'identity') {
    // Content-Length is the encoded size.
    return undefined;
  }
  const contentLength = response.headers.get('Content-Length')?.trim();
  if (!contentLength || !/^\d+$/.test(contentLength)) return undefined;
  const size = Number(contentLength);
  return Number.isSafeInteger(size) ? size : undefined;
}
