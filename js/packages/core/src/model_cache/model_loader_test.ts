/**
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

import {createCacheApiModelCache, QUOTA_MARGIN_BYTES, resetModelCacheStateForTesting} from './cache_api_model_cache.js';
import {setCacheEnvironmentForTesting} from './environment.js';
import {getModelLockName} from './locks.js';
import {ModelCache} from './model_cache.js';
import {type LitertlmSection} from './model_cache_wasm.js';
import {downloadModel, getContentLength, HEADER_FETCH_SIZE} from './model_download.js';
import {readModelLayout} from './model_layout.js';
import {prefetchModel, withModel} from './model_loader.js';
import {getSectionUrl} from './model_manifest.js';
import {ModelLoadProgress} from './model_source.js';
import {buildTestLitertlm, ControlledSource, FakeCacheStorage, FakeLockManager, FakeStorageManager, flush, readAll, streamOf, testData} from './testing/fakes.js';

const FIXTURE_URL = '/testdata/test_embedding_external_weights.litertlm';
const MODEL_URL = 'https://example.com/model.litertlm';
const OTHER_URL = 'https://example.com/other.litertlm';
const LOCK_NAME = getModelLockName(MODEL_URL);
const CHUNK_SIZE = 64 * 1024;

/** A requested byte range, `[start, end)`, or 'all' without a Range header. */
type ServerRequest = {start: number; end: number} | 'all';

/** A fake HTTP server for a model file, with range requests. */
class FakeServer {
  readonly requests: ServerRequest[] = [];
  /** Whether range requests get a 206. Otherwise, they get the whole file. */
  supportsRanges = true;
  /** Whether 206 responses have a Content-Range header. */
  exposesContentRange = true;
  /** Ranges whose response has the wrong Content-Range, by start offset. */
  readonly wrongContentRangeAt = new Set<number>();

  constructor(public file: Uint8Array) {}

  readonly fetch = async (
    url: string,
    init?: RequestInit,
  ): Promise<Response> => {
    const headers = (init?.headers ?? {}) as Record<string, string>;
    const match = /^bytes=(\d+)-(\d+)$/.exec(headers['Range'] ?? '');
    if (!match || !this.supportsRanges) {
      this.requests.push('all');
      return new Response(streamOf(this.file, CHUNK_SIZE), {
        headers: {'Content-Length': String(this.file.length)},
      });
    }
    const start = Number(match[1]);
    const end = Math.min(Number(match[2]) + 1, this.file.length);
    this.requests.push({start, end});
    const responseHeaders: Record<string, string> = {
      'Content-Length': String(end - start),
    };
    if (this.exposesContentRange) {
      const shownStart =
        this.wrongContentRangeAt.has(start) ? start + 1 : start;
      responseHeaders['Content-Range'] =
        `bytes ${shownStart}-${end - 1}/${this.file.length}`;
    }
    return new Response(streamOf(this.file.slice(start, end), CHUNK_SIZE), {
      status: 206,
      headers: responseHeaders,
    });
  };

  /** Number of bytes of the file sent. */
  get bytesSent(): number {
    return this.requests.reduce(
      (sum, r) => sum + (r === 'all' ? this.file.length : r.end - r.start),
      0,
    );
  }
}

/** Reads `count` chunks from a stream, or all of it if `count` is omitted. */
async function readChunks(
  stream: ReadableStream<Uint8Array>,
  count = Infinity,
): Promise<number> {
  const reader = stream.getReader();
  let bytes = 0;
  for (let i = 0; i < count; i++) {
    const {done, value} = await reader.read();
    if (done) break;
    bytes += value.byteLength;
  }
  reader.releaseLock();
  return bytes;
}

describe('withModel', () => {
  let model: Uint8Array<ArrayBuffer>;
  let sections: LitertlmSection[];
  let hashedSections: LitertlmSection[];
  let caches: FakeCacheStorage;
  let storage: FakeStorageManager;
  let locks: FakeLockManager;
  let server: FakeServer;
  let cache: ModelCache;

  beforeAll(async () => {
    const response = await fetch(FIXTURE_URL);
    expect(response.ok).toBeTrue();
    model = new Uint8Array(await response.arrayBuffer());
    sections = (await readModelLayout(async (size) => model.subarray(0, size)))
      .sections;
    hashedSections = sections.filter((section) => section.sha256);
    expect(hashedSections.length).toBeGreaterThan(0);
  });

  async function cachedData(url = MODEL_URL): Promise<Uint8Array | undefined> {
    const blob = await cache.get({url});
    return blob && new Uint8Array(await blob.arrayBuffer());
  }

  /**
   * Returns the sections that weren't requested, not counting the request for
   * the header, which may cover the first sections of a small model.
   */
  function sectionsNotRequested(): LitertlmSection[] {
    return sections.filter(
      (section) =>
        !server.requests.some(
          (r) =>
            r === 'all' ||
            (r.start > 0 &&
              r.start < section.endOffset &&
              r.end > section.beginOffset),
        ),
    );
  }

  beforeEach(() => {
    resetModelCacheStateForTesting();
    caches = new FakeCacheStorage();
    storage = new FakeStorageManager();
    locks = new FakeLockManager();
    server = new FakeServer(model);
    setCacheEnvironmentForTesting({
      caches,
      storage,
      locks,
      storageBuckets: undefined,
      fetch: server.fetch,
      baseUrl: 'https://example.com/',
    });
    cache = createCacheApiModelCache();
  });

  afterEach(() => {
    setCacheEnvironmentForTesting();
    resetModelCacheStateForTesting();
  });

  it('downloads a model that is not cached and stores it', async () => {
    const {result, cacheWrite} = await withModel(
      MODEL_URL,
      {cache},
      async ({blob, stream, size}) => {
        expect(blob).toBeUndefined();
        expect(size).toBe(model.length);
        return readAll(stream!);
      },
    );

    expect(result).toEqual(model);
    expect(cacheWrite).toEqual({cached: true});
    expect(await cachedData()).toEqual(model);
    // The header, then all the sections in one range.
    expect(server.requests).toEqual([
      {start: 0, end: Math.min(HEADER_FETCH_SIZE, model.length)},
      {
        start: sections[0].beginOffset,
        end: sections[sections.length - 1].endOffset,
      },
    ]);
  });

  it('reads a cached model without downloading it', async () => {
    await cache.put({url: MODEL_URL}, new Blob([model]));

    const {result, cacheWrite} = await withModel(
      MODEL_URL,
      {cache},
      async ({blob, stream, size}) => {
        expect(stream).toBeUndefined();
        expect(size).toBe(model.length);
        return new Uint8Array(await blob!.arrayBuffer());
      },
    );

    expect(result).toEqual(model);
    expect(cacheWrite).toEqual({cached: true});
    expect(server.requests).toEqual([]);
  });

  it('only downloads the sections that are not cached', async () => {
    // Another model with the same sections is cached.
    await cache.put({url: OTHER_URL}, new Blob([model]));
    // Drop one of the hashed sections, so that it's downloaded again.
    const dropped = hashedSections[0];
    await (await caches.open('litertlm-models')).delete(
      getSectionUrl(dropped.sha256),
    );

    const {result, cacheWrite} = await withModel(
      MODEL_URL,
      {cache},
      async ({stream}) => readAll(stream!),
    );

    expect(result).toEqual(model);
    expect(cacheWrite).toEqual({cached: true});
    expect(await cachedData()).toEqual(model);
    expect(sectionsNotRequested()).toEqual(
      hashedSections.filter((section) => section !== dropped),
    );
  });

  it('downloads the whole model if the server ignores ranges', async () => {
    server.supportsRanges = false;

    const {result, cacheWrite} = await withModel(
      MODEL_URL,
      {cache},
      async ({stream}) => readAll(stream!),
    );

    expect(result).toEqual(model);
    expect(cacheWrite).toEqual({cached: true});
    expect(server.requests).toEqual(['all']);
  });

  it('reads the rest from a whole response to a later range', async () => {
    await cache.put({url: OTHER_URL}, new Blob([model]));
    await (await caches.open('litertlm-models')).delete(
      getSectionUrl(hashedSections[0].sha256),
    );
    const originalFetch = server.fetch;
    let calls = 0;
    setCacheEnvironmentForTesting({
      caches,
      storage,
      locks,
      storageBuckets: undefined,
      fetch: async (url, init) => {
        server.supportsRanges = calls++ === 0;
        return originalFetch(url, init);
      },
      baseUrl: 'https://example.com/',
    });

    const {result} = await withModel(MODEL_URL, {cache}, async ({stream}) =>
      readAll(stream!),
    );

    expect(result).toEqual(model);
    expect(server.requests[1]).toBe('all');
  });

  it('uses the known size if Content-Range is not exposed', async () => {
    server.exposesContentRange = false;

    const {result, cacheWrite} = await withModel(
      {url: MODEL_URL, size: model.length},
      {cache},
      async ({stream}) => readAll(stream!),
    );

    expect(result).toEqual(model);
    expect(cacheWrite).toEqual({cached: true});
    expect(server.requests.length).toBe(2);
  });

  it('downloads the whole model if its size is unknown', async () => {
    server.exposesContentRange = false;
    spyOn(console, 'warn');

    const {result} = await withModel(MODEL_URL, {cache}, async ({stream}) =>
      readAll(stream!),
    );

    expect(result).toEqual(model);
    expect(server.requests[server.requests.length - 1]).toBe('all');
  });

  it('fails if a range response is for the wrong range', async () => {
    server.wrongContentRangeAt.add(sections[0].beginOffset);
    spyOn(console, 'warn');

    await expectAsync(
      withModel(MODEL_URL, {cache}, async ({stream}) => readAll(stream!)),
    ).toBeRejectedWithError(/Unexpected Content-Range/);
    expect(await cachedData()).toBeUndefined();
  });

  it('downloads a non-.litertlm file without storing it', async () => {
    server.file = testData(100);
    spyOn(console, 'warn');

    const {result, cacheWrite} = await withModel(
      MODEL_URL,
      {cache},
      async ({stream}) => readAll(stream!),
    );

    expect(result).toEqual(testData(100));
    expect(cacheWrite.cached).toBeFalse();
    expect(server.requests[server.requests.length - 1]).toBe('all');
  });

  it('downloads without caching or ranges if there is no cache', async () => {
    const {result, cacheWrite} = await withModel(
      MODEL_URL,
      {},
      async ({stream}) => readAll(stream!),
    );

    expect(result).toEqual(model);
    expect(cacheWrite).toEqual({cached: false});
    expect(server.requests).toEqual(['all']);
    expect(locks.requests).toEqual([]);
  });

  it('holds a shared lock while using a cached model', async () => {
    await cache.put({url: MODEL_URL}, new Blob([model]));
    let modeWhileUsing: LockMode | undefined;

    await withModel(MODEL_URL, {cache}, async () => {
      modeWhileUsing = locks.heldMode(LOCK_NAME);
    });

    expect(modeWhileUsing).toBe('shared');
    await flush();
    expect(locks.heldMode(LOCK_NAME)).toBeUndefined();
  });

  it('holds an exclusive lock until the download is stored', async () => {
    let modeWhileUsing: LockMode | undefined;

    // Reads only part of the model, like C++ when parts of it aren't needed.
    const {cacheWrite} = await withModel(
      MODEL_URL,
      {cache},
      async ({stream}) => {
        modeWhileUsing = locks.heldMode(LOCK_NAME);
        await readChunks(stream!, 1);
      },
    );

    expect(modeWhileUsing).toBe('exclusive');
    expect(cacheWrite).toEqual({cached: true});
    expect(await cachedData()).toEqual(model);
    await flush();
    expect(locks.heldMode(LOCK_NAME)).toBeUndefined();
  });

  it('resolves relative URLs', async () => {
    const fetchSpy = spyOn(server, 'fetch').and.callThrough();
    setCacheEnvironmentForTesting({
      caches,
      storage,
      locks,
      storageBuckets: undefined,
      fetch: fetchSpy,
      baseUrl: 'https://example.com/',
    });

    await withModel('model.litertlm', {cache}, async () => {});

    expect(fetchSpy).toHaveBeenCalledWith(MODEL_URL, jasmine.anything());
    expect(await cachedData()).toBeDefined();
  });

  it('sends the access token with every request', async () => {
    const fetchSpy = spyOn(server, 'fetch').and.callThrough();
    setCacheEnvironmentForTesting({
      caches,
      storage,
      locks,
      storageBuckets: undefined,
      fetch: fetchSpy,
      baseUrl: 'https://example.com/',
    });

    await withModel(
      {url: MODEL_URL, accessToken: 'token'},
      {cache},
      async () => {},
    );

    expect(fetchSpy.calls.count()).toBe(2);
    for (const [, init] of fetchSpy.calls.allArgs()) {
      expect(init!.credentials).toBe('same-origin');
      expect((init!.headers as Record<string, string>)['Authorization']).toBe(
        'Bearer token',
      );
    }
  });

  it('rejects and releases the lock if the download fails', async () => {
    setCacheEnvironmentForTesting({
      caches,
      storage,
      locks,
      storageBuckets: undefined,
      fetch: async () => new Response('', {status: 404}),
      baseUrl: 'https://example.com/',
    });
    const use = jasmine.createSpy('use');

    await expectAsync(withModel(MODEL_URL, {cache}, use)).toBeRejectedWithError(
      /Failed to fetch model file from .* 404/,
    );

    expect(use).not.toHaveBeenCalled();
    await flush();
    expect(locks.heldMode(LOCK_NAME)).toBeUndefined();
  });

  it('reports progress up to the size of the model', async () => {
    const progress: ModelLoadProgress[] = [];

    await withModel(
      MODEL_URL,
      {
        cache,
        onProgress: (p) => {
          progress.push(p);
        },
      },
      async ({stream}) => readAll(stream!),
    );

    expect(progress.length).toBeGreaterThan(1);
    for (const p of progress) {
      expect(p.source).toBe('network');
      expect(p.totalBytes).toBe(model.length);
    }
    expect(progress[progress.length - 1].loadedBytes).toBe(model.length);
  });

  it('cancels the download once the function and write are done', async () => {
    const source = new ControlledSource();
    setCacheEnvironmentForTesting({
      caches,
      storage,
      locks,
      storageBuckets: undefined,
      fetch: async () => new Response(source.stream),
      baseUrl: 'https://example.com/',
    });
    spyOn(cache, 'put').and.rejectWith(new Error('no'));

    const {cacheWrite} = await withModel(MODEL_URL, {cache}, async () => {});

    expect(cacheWrite).toEqual({cached: false, error: new Error('no')});
    await flush();
    expect(source.cancelled).toBeTrue();
  });

  it('stores nothing and rejects if the function throws', async () => {
    const signals: AbortSignal[] = [];
    const originalFetch = server.fetch;
    setCacheEnvironmentForTesting({
      caches,
      storage,
      locks,
      storageBuckets: undefined,
      fetch: async (url, init) => {
        signals.push(init!.signal!);
        return originalFetch(url, init);
      },
      baseUrl: 'https://example.com/',
    });

    await expectAsync(
      withModel(MODEL_URL, {cache}, async ({stream}) => {
        await readChunks(stream!, 1);
        throw new Error('failed');
      }),
    ).toBeRejectedWithError('failed');

    expect(await cachedData()).toBeUndefined();
    await flush();
    expect(locks.heldMode(LOCK_NAME)).toBeUndefined();
    expect(signals.every((signal) => signal.aborted)).toBeTrue();
  });

  it('stores nothing and rejects if aborted during the write', async () => {
    const controller = new AbortController();
    const fakeCache = await caches.open('litertlm-models');
    fakeCache.beforePutChunk = async () => {
      controller.abort(new Error('stop'));
    };

    await expectAsync(
      withModel(MODEL_URL, {cache, signal: controller.signal}, async () => {}),
    ).toBeRejectedWithError('stop');
    expect(await cachedData()).toBeUndefined();
  });

  it('rejects if the signal is already aborted', async () => {
    const controller = new AbortController();
    controller.abort(new Error('aborted'));
    const use = jasmine.createSpy('use');

    await expectAsync(
      withModel(MODEL_URL, {cache, signal: controller.signal}, use),
    ).toBeRejectedWithError('aborted');
    expect(use).not.toHaveBeenCalled();
  });

  it('loads the model without storing it if quota is short', async () => {
    storage.quota = QUOTA_MARGIN_BYTES + 1000;
    storage.usage = 0;

    const {result, cacheWrite} = await withModel(
      MODEL_URL,
      {cache},
      async ({stream}) => readAll(stream!),
    );

    expect(result).toEqual(model);
    expect(cacheWrite.cached).toBeFalse();
    expect(cacheWrite.error).toEqual(
      jasmine.objectContaining({name: 'QuotaExceededError'}),
    );
  });

  it('waits for another download of the same model', async () => {
    let second: Promise<{result: Uint8Array | undefined}> | undefined;

    await withModel(MODEL_URL, {cache}, async ({stream}) => {
      second = withModel(
        MODEL_URL,
        {cache},
        async ({blob}) => blob && new Uint8Array(await blob.arrayBuffer()),
      );
      await flush();
      return readAll(stream!);
    });

    expect((await second!).result).toEqual(model);
    expect(server.requests.length).toBe(2);
  });

  it('treats a failing cache read as a miss', async () => {
    spyOn(cache, 'get').and.rejectWith(new Error('broken'));
    spyOn(console, 'warn');

    const {result} = await withModel(MODEL_URL, {cache}, async ({stream}) =>
      readAll(stream!),
    );

    expect(result).toEqual(model);
  });

  it('cancels the download if use returns early or throws without a cache', async () => {
    const source = new ControlledSource();
    let fetchSignal: AbortSignal | undefined;
    setCacheEnvironmentForTesting({
      caches,
      storage,
      locks,
      storageBuckets: undefined,
      fetch: async (_url, init) => {
        fetchSignal = init?.signal ?? undefined;
        return new Response(source.stream, {
          headers: {'Content-Length': '100'},
        });
      },
      baseUrl: 'https://example.com/',
    });

    await withModel(MODEL_URL, {}, async () => 'done');

    expect(source.cancelled).toBeTrue();
    expect(fetchSignal?.aborted).toBeTrue();

    const failingSource = new ControlledSource();
    let failingSignal: AbortSignal | undefined;
    setCacheEnvironmentForTesting({
      caches,
      storage,
      locks,
      storageBuckets: undefined,
      fetch: async (_url, init) => {
        failingSignal = init?.signal ?? undefined;
        return new Response(failingSource.stream, {
          headers: {'Content-Length': '100'},
        });
      },
      baseUrl: 'https://example.com/',
    });

    await expectAsync(
      withModel(MODEL_URL, {}, async () => {
        throw new Error('boom');
      }),
    ).toBeRejectedWithError('boom');

    expect(failingSource.cancelled).toBeTrue();
    expect(failingSignal?.aborted).toBeTrue();
  });

  it('rejects with signal.reason if aborted during use without a cache', async () => {
    const controller = new AbortController();
    const source = new ControlledSource();
    setCacheEnvironmentForTesting({
      caches,
      storage,
      locks,
      storageBuckets: undefined,
      fetch: async () =>
        new Response(source.stream, {headers: {'Content-Length': '100'}}),
      baseUrl: 'https://example.com/',
    });

    await expectAsync(
      withModel(MODEL_URL, {signal: controller.signal}, async () => {
        controller.abort(new Error('cancelled'));
        return 'ignored';
      }),
    ).toBeRejectedWithError('cancelled');

    expect(source.cancelled).toBeTrue();
  });

  it('aborts in-flight range fetches if use finishes early and cache write fails', async () => {
    let rangeSignal: AbortSignal | undefined;
    let rangeFetchStarted!: () => void;
    const rangeStarted = new Promise<void>((resolve) => {
      rangeFetchStarted = resolve;
    });
    let firstRequest = true;
    setCacheEnvironmentForTesting({
      caches,
      storage,
      locks,
      storageBuckets: undefined,
      fetch: async (url, init) => {
        if (firstRequest) {
          firstRequest = false;
          return server.fetch(url, init);
        }
        rangeSignal = init?.signal ?? undefined;
        rangeFetchStarted();
        return new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => {
            reject(init.signal?.reason ?? new Error('aborted'));
          });
        });
      },
      baseUrl: 'https://example.com/',
    });
    spyOn(cache, 'put').and.callFake(async (_source, data) => {
      const reader = (data as ReadableStream<Uint8Array>).getReader();
      // Pull past the header to trigger the network range fetch, then fail.
      const pulling = (async () => {
        while (true) {
          const {done} = await reader.read();
          if (done) break;
        }
      })();
      await rangeStarted;
      void reader.cancel(new Error('cache full')).catch(() => {});
      void pulling.catch(() => {});
      throw new Error('cache full');
    });
    spyOn(console, 'warn');

    const {result, cacheWrite} = await withModel(
      MODEL_URL,
      {cache},
      async () => 'done',
    );

    expect(result).toBe('done');
    expect(cacheWrite.cached).toBeFalse();
    expect(rangeSignal?.aborted).toBeTrue();
  });

  it('downloads models with empty sections without issuing invalid ranges', async () => {
    const emptyOnly = buildTestLitertlm(
      [
        {begin: 256, end: 256},
        {begin: 256, end: 260, data: new Uint8Array([1, 2, 3, 4])},
      ],
      264,
    );
    server.file = emptyOnly;

    const {result, cacheWrite} = await withModel(
      MODEL_URL,
      {cache},
      async ({stream}) => readAll(stream!),
    );

    expect(result).toEqual(emptyOnly);
    expect(cacheWrite).toEqual({cached: true});
    for (const req of server.requests) {
      if (req !== 'all') {
        expect(req.end).toBeGreaterThan(req.start);
      }
    }
  });

  it('fails if a non-206 fallback response to a later range is truncated', async () => {
    let calls = 0;
    setCacheEnvironmentForTesting({
      caches,
      storage,
      locks,
      storageBuckets: undefined,
      fetch: async (url, init) => {
        calls++;
        if (calls === 1) return server.fetch(url, init);
        // Return a truncated 200 response to the section range request.
        return new Response(
          streamOf(model.slice(0, model.length - 10), CHUNK_SIZE),
          {headers: {'Content-Length': String(model.length - 10)}},
        );
      },
      baseUrl: 'https://example.com/',
    });
    spyOn(console, 'warn');

    await expectAsync(
      withModel(MODEL_URL, {cache}, async ({stream}) => readAll(stream!)),
    ).toBeRejected();
  });

  it('cancels the header range response body when Content-Range is missing without size', async () => {
    const headerSource = new ControlledSource();
    let calls = 0;
    setCacheEnvironmentForTesting({
      caches,
      storage,
      locks,
      storageBuckets: undefined,
      fetch: async (url, init) => {
        calls++;
        if (calls === 1) {
          return new Response(headerSource.stream, {status: 206});
        }
        return server.fetch(url, init);
      },
      baseUrl: 'https://example.com/',
    });

    const {result} = await withModel(
      MODEL_URL,
      {cache},
      async ({stream}) => readAll(stream!),
    );

    expect(result).toEqual(model);
    expect(headerSource.cancelled).toBeTrue();
  });

  it('ignores a cached section whose size does not match the header', async () => {
    const target = hashedSections[0];
    const wrongSizeCache: ModelCache = {
      name: 'wrong-size',
      get: async () => undefined,
      getSections: async () =>
        new Map([[target.sha256!, new Blob([new Uint8Array(1)])]]),
      put: async (_source, data) => {
        if (data instanceof ReadableStream) {
          await data.cancel();
        }
      },
    };

    const {result} = await withModel(
      MODEL_URL,
      {cache: wrongSizeCache},
      async ({stream}) => readAll(stream!),
    );

    expect(result).toEqual(model);
    expect(
      server.requests.some(
        (r) =>
          r !== 'all' && r.start <= target.beginOffset && r.end >= target.endOffset,
      ),
    ).toBeTrue();
  });

  it('cancels an in-flight range response body when the download stream is cancelled', async () => {
    const rangeSource = new ControlledSource();
    let rangeStart = 0;
    let calls = 0;
    setCacheEnvironmentForTesting({
      caches,
      storage,
      locks,
      storageBuckets: undefined,
      fetch: async (url, init) => {
        calls++;
        if (calls === 1) return server.fetch(url, init);
        const match = /^bytes=(\d+)-(\d+)$/.exec(
          ((init?.headers ?? {}) as Record<string, string>)['Range'] ?? '',
        )!;
        const start = Number(match[1]);
        const end = Math.min(Number(match[2]) + 1, model.length);
        rangeStart = start;
        rangeSource.enqueue(model.slice(start, Math.min(start + 16, end)));
        return new Response(rangeSource.stream, {
          status: 206,
          headers: {
            'Content-Length': String(end - start),
            'Content-Range': `bytes ${start}-${end - 1}/${model.length}`,
          },
        });
      },
      baseUrl: 'https://example.com/',
    });

    const {stream} = await downloadModel(
      {url: MODEL_URL},
      cache,
      new AbortController().signal,
    );
    const reader = stream.getReader();
    let bytesRead = 0;
    while (calls < 2 || bytesRead <= rangeStart) {
      const {done, value} = await reader.read();
      if (done) break;
      bytesRead += value.byteLength;
    }

    await reader.cancel();
    expect(rangeSource.cancelled).toBeTrue();
  });

  it('cancels the response body on a non-OK HTTP response', async () => {
    const errorSource = new ControlledSource();
    setCacheEnvironmentForTesting({
      caches,
      storage,
      locks,
      storageBuckets: undefined,
      fetch: async () => new Response(errorSource.stream, {status: 404}),
      baseUrl: 'https://example.com/',
    });

    await expectAsync(
      withModel(MODEL_URL, {cache: undefined}, async () => 'unused'),
    ).toBeRejectedWithError(/404/);
    expect(errorSource.cancelled).toBeTrue();
  });

  it('rejects immediately without fetching when already aborted without a cache', async () => {
    const controller = new AbortController();
    controller.abort(new Error('already cancelled'));
    const use = jasmine.createSpy('use');

    await expectAsync(
      withModel(MODEL_URL, {signal: controller.signal}, use),
    ).toBeRejectedWithError('already cancelled');
    expect(server.requests).toEqual([]);
    expect(use).not.toHaveBeenCalled();
  });

  it('falls back to the network if a cached section fails before or during reading', async () => {
    const evicted = hashedSections[0];
    const evictedSize = evicted.endOffset - evicted.beginOffset;
    const partialBytes = Math.min(16, evictedSize - 1);
    expect(partialBytes).toBeGreaterThan(0);

    // Case 1: Blob fails immediately (e.g. deleted by concurrent GC).
    const brokenBlob = {
      size: evictedSize,
      stream: () =>
        new ReadableStream<Uint8Array>({
          start(controller) {
            controller.error(new DOMException('Gone', 'NotFoundError'));
          },
        }),
    } as unknown as Blob;
    const evictedCache: ModelCache = {
      name: 'evicted',
      get: async () => undefined,
      getSections: async () => new Map([[evicted.sha256!, brokenBlob]]),
      put: async (_source, data) => {
        if (data instanceof ReadableStream) await data.cancel();
      },
    };
    spyOn(console, 'warn');

    const {result: fullFallback} = await withModel(
      MODEL_URL,
      {cache: evictedCache},
      async ({stream}) => readAll(stream!),
    );
    expect(fullFallback).toEqual(model);
    expect(server.requests).toContain({
      start: evicted.beginOffset,
      end: evicted.endOffset,
    });

    // Case 2: Blob fails mid-section; only the remaining bytes are fetched.
    server.requests.length = 0;
    const midFailBlob = {
      size: evictedSize,
      stream: () => {
        let sent = false;
        return new ReadableStream<Uint8Array>({
          pull(controller) {
            if (!sent) {
              sent = true;
              controller.enqueue(
                model.slice(
                  evicted.beginOffset,
                  evicted.beginOffset + partialBytes,
                ),
              );
              return;
            }
            controller.error(new DOMException('Gone', 'NotReadableError'));
          },
        });
      },
    } as unknown as Blob;
    const midFailCache: ModelCache = {
      name: 'mid-fail',
      get: async () => undefined,
      getSections: async () => new Map([[evicted.sha256!, midFailBlob]]),
      put: async (_source, data) => {
        if (data instanceof ReadableStream) await data.cancel();
      },
    };

    const {result: partialFallback} = await withModel(
      MODEL_URL,
      {cache: midFailCache},
      async ({stream}) => readAll(stream!),
    );
    expect(partialFallback).toEqual(model);
    expect(server.requests).toContain({
      start: evicted.beginOffset + partialBytes,
      end: evicted.endOffset,
    });
  });

  it('treats empty or non-decimal Content-Length headers as unknown', () => {
    for (const value of ['', '   ', '1e3', '0x10', '-1', '1.5', 'abc']) {
      const response = new Response('', {headers: {'Content-Length': value}});
      expect(getContentLength(response)).withContext(value).toBeUndefined();
    }
    expect(
      getContentLength(new Response('', {headers: {'Content-Length': '0'}})),
    ).toBe(0);
    expect(
      getContentLength(
        new Response('', {headers: {'Content-Length': ' 1234 '}}),
      ),
    ).toBe(1234);
  });

  it('cancels promptly without hanging while a range fetch or read is pending', async () => {
    // Pending fetchRange(): cancel() aborts the fetch signal immediately.
    let rangeSignal: AbortSignal | undefined;
    let calls = 0;
    setCacheEnvironmentForTesting({
      caches,
      storage,
      locks,
      storageBuckets: undefined,
      fetch: async (url, init) => {
        calls++;
        if (calls === 1) return server.fetch(url, init);
        rangeSignal = init?.signal ?? undefined;
        return new Promise<Response>((_resolve, reject) => {
          init?.signal?.addEventListener('abort', () => {
            reject(init.signal?.reason ?? new Error('aborted'));
          });
        });
      },
      baseUrl: 'https://example.com/',
    });

    const first = await downloadModel(
      {url: MODEL_URL},
      cache,
      new AbortController().signal,
    );
    const reader1 = first.stream.getReader();
    // Read header chunk, then trigger the hanging range fetch.
    await reader1.read();
    const pendingRead1 = reader1.read();
    await flush();
    expect(calls).toBe(2);
    await reader1.cancel(new Error('stop fetch'));
    await pendingRead1;
    expect(rangeSignal?.aborted).toBeTrue();

    // Pending Response.body read(): cancel() cancels the inner stream directly.
    const rangeSource = new ControlledSource();
    calls = 0;
    setCacheEnvironmentForTesting({
      caches,
      storage,
      locks,
      storageBuckets: undefined,
      fetch: async (url, init) => {
        calls++;
        if (calls === 1) return server.fetch(url, init);
        const match = /^bytes=(\d+)-(\d+)$/.exec(
          ((init?.headers ?? {}) as Record<string, string>)['Range'] ?? '',
        )!;
        const start = Number(match[1]);
        const end = Math.min(Number(match[2]) + 1, model.length);
        return new Response(rangeSource.stream, {
          status: 206,
          headers: {
            'Content-Length': String(end - start),
            'Content-Range': `bytes ${start}-${end - 1}/${model.length}`,
          },
        });
      },
      baseUrl: 'https://example.com/',
    });

    const second = await downloadModel(
      {url: MODEL_URL},
      cache,
      new AbortController().signal,
    );
    const reader2 = second.stream.getReader();
    await reader2.read();
    const pendingRead2 = reader2.read();
    await flush();
    expect(calls).toBe(2);
    await reader2.cancel(new Error('stop body'));
    await pendingRead2;
    expect(rangeSource.cancelled).toBeTrue();
  });

  it('strips query parameters and fragments from logged URLs and errors', async () => {
    const signedUrl = 'https://example.com/model.litertlm?sig=secret#frag';
    const warnSpy = spyOn(console, 'warn');
    setCacheEnvironmentForTesting({
      caches,
      storage,
      locks,
      storageBuckets: undefined,
      fetch: async () => new Response('', {status: 404}),
      baseUrl: 'https://example.com/',
    });

    await expectAsync(
      withModel(signedUrl, {}, async () => {}),
    ).toBeRejectedWithError(
      /Failed to fetch model file from https:\/\/example\.com\/model\.litertlm: 404/,
    );

    spyOn(cache, 'get').and.rejectWith(new Error('broken'));
    setCacheEnvironmentForTesting({
      caches,
      storage,
      locks,
      storageBuckets: undefined,
      fetch: server.fetch,
      baseUrl: 'https://example.com/',
    });
    await withModel(signedUrl, {cache}, async ({stream}) => readAll(stream!));
    for (const args of warnSpy.calls.allArgs()) {
      expect(String(args[0])).not.toContain('secret');
      expect(String(args[0])).not.toContain('#frag');
    }
  });

  it('rejects without fetching or calling use if aborted during cache lookup', async () => {
    // Cache miss aborted during cache.get().
    const missController = new AbortController();
    const missUse = jasmine.createSpy('missUse');
    spyOn(cache, 'get').and.callFake(async () => {
      missController.abort(new Error('aborted on miss'));
      return undefined;
    });

    await expectAsync(
      withModel(MODEL_URL, {cache, signal: missController.signal}, missUse),
    ).toBeRejectedWithError('aborted on miss');
    expect(server.requests).toEqual([]);
    expect(missUse).not.toHaveBeenCalled();

    // Cache hit aborted during cache.get().
    const hitController = new AbortController();
    const hitUse = jasmine.createSpy('hitUse');
    (cache.get as jasmine.Spy).and.callFake(async () => {
      hitController.abort(new Error('aborted on hit'));
      return new Blob([model]);
    });

    await expectAsync(
      withModel(MODEL_URL, {cache, signal: hitController.signal}, hitUse),
    ).toBeRejectedWithError('aborted on hit');
    expect(server.requests).toEqual([]);
    expect(hitUse).not.toHaveBeenCalled();
  });

  it('stops streaming cached sections immediately when signal aborts', async () => {
    const target = hashedSections[0];
    const targetSize = target.endOffset - target.beginOffset;
    const blobSource = new ControlledSource();
    const slowBlob = {
      size: targetSize,
      stream: () => blobSource.stream,
    } as unknown as Blob;
    const cachedSectionsCache: ModelCache = {
      name: 'abort-cached',
      get: async () => undefined,
      getSections: async () => new Map([[target.sha256!, slowBlob]]),
      put: async (_source, data) => {
        if (data instanceof ReadableStream) await data.cancel();
      },
    };
    const warnSpy = spyOn(console, 'warn');
    const controller = new AbortController();

    const {stream} = await downloadModel(
      {url: MODEL_URL},
      cachedSectionsCache,
      controller.signal,
    );
    const reader = stream.getReader();
    // Drain header bytes until the stream reaches the cached section.
    let bytesRead = 0;
    while (bytesRead < target.beginOffset) {
      const {done, value} = await reader.read();
      if (done) break;
      bytesRead += value.byteLength;
    }
    const pendingRead = reader.read();
    await flush();
    const requestsBeforeAbort = server.requests.length;

    controller.abort(new Error('stop cached read'));

    await expectAsync(pendingRead).toBeRejectedWithError('stop cached read');
    await flush();
    expect(blobSource.cancelled).toBeTrue();
    expect(warnSpy).not.toHaveBeenCalled();
    expect(server.requests.length).toBe(requestsBeforeAbort);
  });
});

describe('prefetchModel', () => {
  let model: Uint8Array<ArrayBuffer>;
  let server: FakeServer;
  let caches: FakeCacheStorage;

  beforeAll(async () => {
    const response = await fetch(FIXTURE_URL);
    model = new Uint8Array(await response.arrayBuffer());
  });

  beforeEach(() => {
    resetModelCacheStateForTesting();
    caches = new FakeCacheStorage();
    server = new FakeServer(model);
    setCacheEnvironmentForTesting({
      caches,
      storage: new FakeStorageManager(),
      locks: new FakeLockManager(),
      storageBuckets: undefined,
      fetch: server.fetch,
      baseUrl: 'https://example.com/',
    });
  });

  afterEach(() => {
    setCacheEnvironmentForTesting();
    resetModelCacheStateForTesting();
  });

  it('stores a model in the cache', async () => {
    const cache = createCacheApiModelCache();

    await prefetchModel(MODEL_URL, {cache});

    const blob = await cache.get({url: MODEL_URL});
    expect(new Uint8Array(await blob!.arrayBuffer())).toEqual(model);
  });

  it('only downloads the sections that are not cached', async () => {
    const cache = createCacheApiModelCache();
    await cache.put({url: OTHER_URL}, new Blob([model]));

    await prefetchModel(MODEL_URL, {cache});

    const blob = await cache.get({url: MODEL_URL});
    expect(new Uint8Array(await blob!.arrayBuffer())).toEqual(model);
    expect(server.bytesSent).toBeLessThan(model.length);
  });

  it('does nothing if the model is cached', async () => {
    const cache = createCacheApiModelCache();
    await cache.put({url: MODEL_URL}, new Blob([model]));
    const progress: ModelLoadProgress[] = [];

    await prefetchModel(MODEL_URL, {
      cache,
      onProgress: (p) => {
        progress.push(p);
      },
    });

    expect(server.requests).toEqual([]);
    expect(progress).toEqual([
      {
        source: 'cache',
        cacheName: 'litertlm-models',
        loadedBytes: model.length,
        totalBytes: model.length,
      },
    ]);
  });

  it('rejects if the model could not be stored', async () => {
    await expectAsync(
      prefetchModel(
        {url: MODEL_URL, size: model.length + 1},
        {cache: createCacheApiModelCache()},
      ),
    ).toBeRejected();
  });

  it('rejects if there is no cache', async () => {
    await expectAsync(prefetchModel(MODEL_URL)).toBeRejectedWithError(
      /No model cache is available/,
    );
  });

  it('stores a hf:// model under the key the engine uses', async () => {
    const digest = await crypto.subtle.digest('SHA-256', model);
    const sha256 = Array.from(new Uint8Array(digest), (b) =>
      b.toString(16).padStart(2, '0'),
    ).join('');
    const commit = 'c0ffee'.padEnd(40, '0');
    const requested: string[] = [];
    setCacheEnvironmentForTesting({
      caches,
      storage: new FakeStorageManager(),
      locks: new FakeLockManager(),
      storageBuckets: undefined,
      fetch: async (url, init) => {
        requested.push(url);
        if (url.includes('/api/models/')) {
          return new Response(
            JSON.stringify({
              sha: commit,
              siblings: [
                {
                  rfilename: 'model.litertlm',
                  lfs: {sha256: 'ab'.repeat(32), size: 1},
                },
                {
                  rfilename: 'model-gpu.litertlm',
                  lfs: {sha256, size: model.length},
                },
              ],
            }),
          );
        }
        return server.fetch(url, init);
      },
      baseUrl: 'https://example.com/',
    });
    const cache = createCacheApiModelCache();

    await prefetchModel('hf://org/repo', {cache});

    // The default file, -gpu.litertlm, downloaded from the resolved commit.
    expect(requested).toContain(
      `https://huggingface.co/org/repo/resolve/${commit}/model-gpu.litertlm`,
    );
    // Cached by the file's SHA-256, which is what a resolved hf:// source is
    // keyed by.
    expect(await cache.list!()).toEqual([
      jasmine.objectContaining({key: sha256, sha256, size: model.length}),
    ]);
  });
});
