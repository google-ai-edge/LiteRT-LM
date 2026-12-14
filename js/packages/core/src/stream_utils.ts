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

import {BlobDataStreamWrapper} from './blob_data_stream_wrapper.js';
import {Cleanup} from './cleanup.js';
import {getDefaultModelCache} from './model_cache/cache_api_model_cache.js';
import {reportProgress, withModel} from './model_cache/model_loader.js';
import {resolveModelUrl} from './model_cache/model_source.js';
import {ResolvedModel} from './model_input.js';
import {ModelLoadSettings} from './model_load_settings.js';
import {ReadableStreamDataStreamResult, ReadableStreamDataStreamWrapper, ReadableStreamDataStreamWrapperInterface, toError, toNumber} from './readable_stream_data_stream_wrapper.js';
import {LiteRtLmWasm, ModelAssets, unwrapWasmResult} from './wasm_binding_types.js';

/**
 * Converts a model source (URL string, `ModelSource`, Blob, or ReadableStream)
 * into a ReadableStream. `hf://` URIs must be resolved first, with
 * `resolveModelInput()`.
 */
export async function modelToStream(model: ResolvedModel):
    Promise<ReadableStream<Uint8Array>> {
  if (model instanceof ReadableStream) {
    return model;
  }
  if (model instanceof Blob) {
    return model.stream();
  }

  const source = typeof model === 'string' ? {url: model} : model;
  const init: RequestInit = {credentials: 'same-origin'};
  if (source.accessToken) {
    init.headers = {'Authorization': `Bearer ${source.accessToken}`};
  }
  const response = await fetch(resolveModelUrl(source.url), init);
  if (!response.ok) {
    throw new Error(`Failed to fetch model file from ${source.url}`);
  }
  return response.body!;
}

/**
 * Wraps a data stream wrapper to fail reads once `signal` is aborted, and to
 * report how many bytes have been read.
 */
class MonitoredDataStreamWrapper implements
    ReadableStreamDataStreamWrapperInterface {
  private readonly abortListeners = new Set<() => void>();

  constructor(
      private readonly wrapper: ReadableStreamDataStreamWrapperInterface,
      private readonly signal?: AbortSignal,
      private readonly onRead?: (count: number) => void) {}

  readAndDiscard(
      destAddress: number, offset: number|bigint,
      count: number|bigint): Promise<ReadableStreamDataStreamResult> {
    return this.read(
        () => this.wrapper.readAndDiscard(destAddress, offset, count), count);
  }

  readAndPreserve(
      destAddress: number, offset: number|bigint,
      count: number|bigint): Promise<ReadableStreamDataStreamResult> {
    return this.read(
        () => this.wrapper.readAndPreserve(destAddress, offset, count), count);
  }

  discard(offset: number|bigint, count: number|bigint):
      ReadableStreamDataStreamResult {
    return this.wrapper.discard(offset, count);
  }

  close(): void {
    for (const cleanup of this.abortListeners) {
      cleanup();
    }
    this.abortListeners.clear();
    this.wrapper.close();
  }

  private async read(
      read: () => Promise<ReadableStreamDataStreamResult>,
      count: number|bigint): Promise<ReadableStreamDataStreamResult> {
    const signal = this.signal;
    if (signal?.aborted) {
      this.wrapper.close();
      return {error: toError(signal.reason)};
    }
    let result: ReadableStreamDataStreamResult;
    if (!signal) {
      result = await read();
    } else {
      let removeListener!: () => void;
      const aborted = new Promise<ReadableStreamDataStreamResult>(resolve => {
        const onAbort = () => {
          this.wrapper.close();
          resolve({error: toError(signal.reason)});
        };
        removeListener = () => {
          signal.removeEventListener('abort', onAbort);
          this.abortListeners.delete(removeListener);
        };
        this.abortListeners.add(removeListener);
        signal.addEventListener('abort', onAbort, {once: true});
      });
      const pendingRead = read();
      void pendingRead.catch(() => {});
      try {
        result = await Promise.race([pendingRead, aborted]);
      } finally {
        removeListener();
      }
      if (signal.aborted && !result.error) {
        this.wrapper.close();
        return {error: toError(signal.reason)};
      }
    }
    if (!result.error) {
      this.onRead?.(toNumber(count));
    }
    return result;
  }
}

/** A streaming Wasm `ModelAssets`. */
export declare interface StreamingModelAssets {
  modelAssets: ModelAssets;
  /** Deletes `modelAssets`, leaving the underlying data stream alive. */
  cleanupModelAssets: () => void;
}

/** Options for `createStreamingModelAssets()`. */
export declare interface StreamingModelAssetsOptions {
  /** Fails reads of the model once aborted. */
  signal?: AbortSignal;
  /** Called with the number of bytes read, after each read. */
  onRead?: (count: number) => void;
}

/**
 * Creates a streaming Wasm `ModelAssets` from a model source (URL string,
 * `ModelSource`, Blob, or ReadableStream) and registers cleanup callbacks for
 * the underlying `ReadableStreamDataStream` and `ModelAssets`. Doesn't use the
 * model cache; see `withModelAssets()`.
 */
export async function createStreamingModelAssets(
    model: ResolvedModel,
    wasm: LiteRtLmWasm,
    cleanup: Cleanup,
    options: StreamingModelAssetsOptions = {},
    ): Promise<StreamingModelAssets> {
  const getWasmHeap = () => wasm.HEAPU8;
  let streamWrapper: ReadableStreamDataStreamWrapperInterface =
      model instanceof Blob ?
      new BlobDataStreamWrapper(model, getWasmHeap) :
      new ReadableStreamDataStreamWrapper(
          await modelToStream(model), getWasmHeap);
  if (options.signal || options.onRead) {
    streamWrapper = new MonitoredDataStreamWrapper(
        streamWrapper, options.signal, options.onRead);
  }
  const dataStream = wasm.ReadableStreamDataStream.create(streamWrapper);
  cleanup.add(() => {
    dataStream.delete();
    // C++ also closes the wrapper when it's done with the stream, but it may
    // still be holding a reference here.
    streamWrapper.close();
  });
  const modelAssets =
      unwrapWasmResult(wasm.ModelAssets.createStreaming(dataStream));
  const cleanupModelAssets = cleanup.add(() => {
    modelAssets.delete();
  });
  return {modelAssets, cleanupModelAssets};
}

/**
 * Creates a streaming Wasm `ModelAssets` for a model and runs `use` with it,
 * which should create the engine. Cleanup callbacks are registered like in
 * `createStreamingModelAssets()`. `hf://` URIs must be resolved first, with
 * `resolveModelInput()`.
 *
 * Models given by URL or `ModelSource` are read from the model cache if
 * they're in it, and stored in it otherwise (see `ModelLoadSettings`). The
 * model's lock is held while `use` runs, and this resolves once a downloaded
 * model has been stored. If `use` throws, the cache write is aborted.
 */
export async function withModelAssets<T>(
    model: ResolvedModel, wasm: LiteRtLmWasm, cleanup: Cleanup,
    settings: ModelLoadSettings,
    use: (assets: StreamingModelAssets) => Promise<T>): Promise<T> {
  const {signal, onModelLoadProgress} = settings;
  signal?.throwIfAborted();
  if (model instanceof Blob || model instanceof ReadableStream) {
    return use(
        await createStreamingModelAssets(model, wasm, cleanup, {signal}));
  }
  const cache = settings.modelCache === false ?
      undefined :
      settings.modelCache ?? getDefaultModelCache();
  const {result} = await withModel(
      model, {
        cache,
        persistentStorage: settings.persistentStorage,
        onProgress: onModelLoadProgress,
        signal,
      },
      async ({blob, stream}) => {
        if (!blob) {
          return use(await createStreamingModelAssets(
              stream!, wasm, cleanup, {signal}));
        }
        let onRead: ((count: number) => void)|undefined;
        if (onModelLoadProgress) {
          const progress = {
            source: 'cache' as const,
            cacheName: cache?.name,
            loadedBytes: 0,
            totalBytes: blob.size,
          };
          reportProgress(onModelLoadProgress, {...progress});
          onRead = count => {
            progress.loadedBytes =
                Math.min(progress.loadedBytes + count, blob.size);
            reportProgress(onModelLoadProgress, {...progress});
          };
        }
        return use(await createStreamingModelAssets(
            blob, wasm, cleanup, {signal, onRead}));
      });
  return result;
}
