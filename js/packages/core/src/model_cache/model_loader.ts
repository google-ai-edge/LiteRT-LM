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

import {getDefaultModelCache} from './cache_api_model_cache.js';
import {resolveHuggingFaceSource} from './hugging_face_selection.js';
import {getModelLockName, withLock} from './locks.js';
import {ModelCache} from './model_cache.js';
import {downloadModel} from './model_download.js';
import {getCacheKey, ModelLoadProgress, ModelSource, redactUrlForLogging, toModelSource} from './model_source.js';
import {createMonitoredStream, type MonitoredStream} from './stream_helpers.js';
import {teeStream} from './tee_stream.js';

/** Options for `withModel()`. */
export declare interface WithModelOptions {
  /** Cache to read the model from, and to store it in when downloaded. */
  cache?: ModelCache;
  /**
   * Whether to request persistent storage after storing the model. Defaults
   * to the cache's own setting.
   */
  persistentStorage?: boolean;
  /**
   * Reports download progress. Reads of a cached model aren't reported. When
   * some of a downloaded model's sections are read from the cache, the
   * progress counts them too.
   */
  onProgress?: (progress: ModelLoadProgress) => void;
  /** Aborts loading the model, the download and the cache write. */
  signal?: AbortSignal;
}

/**
 * A model passed to the function given to `withModel()`. Exactly one of `blob`
 * and `stream` is set.
 */
export declare interface LoadedModel {
  /** The cached model, on a cache hit. */
  readonly blob?: Blob;
  /**
   * The model's download, on a cache miss. Sections that are already cached
   * are read from the cache instead of the network. It's cancelled once the
   * function settles, so that the cache write doesn't wait for it.
   *
   * Chunks yielded by this stream may be reused views into a ring buffer (see
   * `teeStream()`) that are only valid until the next read. Copy a chunk (e.g.
   * `chunk.slice()`) if you need to retain it across reads.
   */
  readonly stream?: ReadableStream<Uint8Array>;
  /** The model's size, if known. */
  readonly size?: number;
}

/** Outcome of storing a downloaded model in the cache. */
export declare interface CacheWriteResult {
  /** Whether the model is now in the cache. */
  cached: boolean;
  /** Why the model wasn't stored, if it should have been. */
  error?: unknown;
}

/** Result of `withModel()`. */
export declare interface WithModelResult<T> {
  /** What the function returned. */
  result: T;
  /** Whether the model was stored in (or read from) the cache. */
  cacheWrite: CacheWriteResult;
}

/**
 * Loads a model and runs `use` with it, reading it from `cache` if it's there
 * and downloading it otherwise. A downloaded model is stored in `cache` while
 * `use` reads it.
 *
 * The model's Web Lock (see `ModelCache`) is held until `use` has finished
 * and the model has been stored: shared while reading a cached model, and
 * exclusive while downloading one, so that other tabs wait for the download
 * instead of repeating it.
 *
 * If `use` throws, the cache write is aborted and nothing is stored. Failing
 * to store the model is logged and reported in `cacheWrite`, but doesn't
 * affect `use`. Aborting `signal` before the model has been stored aborts the
 * download and the cache write, and rejects with the signal's reason.
 */
export async function withModel<T>(
    model: string|ModelSource, options: WithModelOptions,
    use: (model: LoadedModel) => Promise<T>): Promise<WithModelResult<T>> {
  const source = toModelSource(model);
  const {cache, signal} = options;
  signal?.throwIfAborted();
  if (!cache) {
    return download(source, options, use);
  }

  const lockName = getModelLockName(getCacheKey(source));
  const hit = await withLock(lockName, 'shared', async () => {
    const blob = await getQuietly(cache, source);
    signal?.throwIfAborted();
    return blob && useCachedModel(blob, use);
  }, signal);
  if (hit) return hit;

  // Take the exclusive lock to download the model. If another tab was
  // downloading it, it's cached now, and is read while holding the exclusive
  // lock. That only delays other tabs reading it until `use` finishes.
  return withLock(lockName, 'exclusive', async () => {
    const blob = await getQuietly(cache, source);
    signal?.throwIfAborted();
    return blob ? useCachedModel(blob, use) : download(source, options, use);
  }, signal);
}

async function useCachedModel<T>(
    blob: Blob,
    use: (model: LoadedModel) => Promise<T>): Promise<WithModelResult<T>> {
  return {
    result: await use({blob, size: blob.size}),
    cacheWrite: {cached: true},
  };
}

/** Like `cache.get()`, but treats errors as misses. */
async function getQuietly(
    cache: ModelCache, source: ModelSource): Promise<Blob|undefined> {
  try {
    return await cache.get(source);
  } catch (e) {
    console.warn(
        `Failed to read ${redactUrlForLogging(source.url)} from the '${
            cache.name}' cache`,
        e);
    return undefined;
  }
}

/**
 * Downloads a model and runs `use` with it, storing the model in
 * `options.cache` at the same time if it's set. With a cache, only the
 * sections that the cache doesn't have are downloaded (see `downloadModel()`).
 */
async function download<T>(
    source: ModelSource, options: WithModelOptions,
    use: (model: LoadedModel) => Promise<T>): Promise<WithModelResult<T>> {
  const {cache, signal} = options;
  const controller = new AbortController();
  let network: MonitoredStream|undefined;
  const onAbort = () => {
    controller.abort(signal?.reason);
    network?.abort(signal?.reason);
  };
  if (signal?.aborted) {
    onAbort();
  } else {
    signal?.addEventListener('abort', onAbort);
  }
  try {
    const {stream, size} =
        await downloadModel(source, cache, controller.signal);
    network = createMonitoredStream(stream, {
      onProgress: loadedBytes => {
        reportProgress(
            options.onProgress,
            {source: 'network', loadedBytes, totalBytes: size});
      },
    });
    if (!cache) {
      let result: T;
      try {
        result = await use({stream: network.stream, size});
      } finally {
        const closed =
            new Error('The model stream was closed after loading finished');
        network.abort(closed);
        controller.abort(closed);
      }
      signal?.throwIfAborted();
      return {
        result,
        cacheWrite: {cached: false},
      };
    }

    const [loaderStream, cacheStream] = teeStream(network.stream);
    // Lets the loader's branch be cancelled after `use` has locked it.
    const loaderBranch = createMonitoredStream(loaderStream);
    // Lets the cache write be aborted after cache.put() has locked the stream,
    // and makes sure a truncated download is never stored.
    const cacheBranch =
        createMonitoredStream(cacheStream, {expectedSize: size});
    const cacheWrite = (async (): Promise<CacheWriteResult> => {
      try {
        await cache.put({...source, size}, cacheBranch.stream, {
          signal: controller.signal,
          persistentStorage: options.persistentStorage,
        });
        return {cached: true};
      } catch (e) {
        // Stop the tee from waiting for the cache branch.
        cacheBranch.abort(e);
        if (!controller.signal.aborted) {
          console.warn(
              `Failed to store ${redactUrlForLogging(source.url)} in the '${
                  cache.name}' cache`,
              e);
        }
        return {cached: false, error: e};
      }
    })();

    let result: T;
    try {
      result = await use({stream: loaderBranch.stream, size});
    } catch (e) {
      controller.abort(e);
      loaderBranch.abort(e);
      cacheBranch.abort(e);
      network.abort(e);
      await cacheWrite;
      throw e;
    }
    const closed =
        new Error('The model stream was closed after loading finished');
    // `use` may not have read the whole model, and may still hold the stream.
    // Stop the tee from waiting for it, so the rest goes to the cache.
    loaderBranch.abort(closed);
    const cacheWriteResult = await cacheWrite;
    network.abort(closed);
    controller.abort(closed);
    signal?.throwIfAborted();
    return {result, cacheWrite: cacheWriteResult};
  } finally {
    signal?.removeEventListener('abort', onAbort);
  }
}

/** Calls a progress callback, logging errors instead of throwing them. */
export function reportProgress(
    onProgress: ((progress: ModelLoadProgress) => void)|undefined,
    progress: ModelLoadProgress): void {
  if (!onProgress) return;
  try {
    onProgress(progress);
  } catch (e) {
    console.error('Error in model load progress callback', e);
  }
}

/** Options for `prefetchModel()`. */
export declare interface PrefetchModelOptions {
  /** The cache to store the model in. Defaults to `getDefaultModelCache()`. */
  cache?: ModelCache;
  onProgress?: (progress: ModelLoadProgress) => void;
  signal?: AbortSignal;
}

/**
 * Downloads a model and stores it in a cache without loading it, unless it's
 * already cached. Rejects if the model couldn't be stored.
 *
 * `model` can be a `hf://` URI, or a `ModelSource` with one. Without a path,
 * the file is chosen like `Engine.create()` does when no backend is given (a
 * `-gpu.litertlm` file if there is one; see `ModelInput` in
 * `@litert-lm/core`), so creating an engine with the same URI and no backend
 * then loads it from the cache. For exact control over the file, give its
 * commit and path, e.g. `hf://org/repo@<commit>/<path>`, or use a plain URL.
 */
export async function prefetchModel(
    model: string|ModelSource,
    options: PrefetchModelOptions = {}): Promise<void> {
  const cache = options.cache ?? getDefaultModelCache();
  if (!cache) {
    throw new Error(
        'No model cache is available. Pass one in the `cache` option.');
  }
  let source = toModelSource(model);
  if (source.url.startsWith('hf://')) {
    ({source} =
         await resolveHuggingFaceSource(source, {signal: options.signal}));
  }
  const {cacheWrite} =
      await withModel(source, {...options, cache}, async ({blob}) => {
        if (blob) {
          reportProgress(options.onProgress, {
            source: 'cache',
            cacheName: cache.name,
            loadedBytes: blob.size,
            totalBytes: blob.size,
          });
        }
        // On a miss, only the cache write needs the download.
      });
  if (!cacheWrite.cached) {
    throw cacheWrite.error;
  }
}
