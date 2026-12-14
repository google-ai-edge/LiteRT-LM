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
import {createCacheApiModelCache, resetModelCacheStateForTesting} from './model_cache/cache_api_model_cache.js';
import {setCacheEnvironmentForTesting} from './model_cache/environment.js';
import {getModelLockName} from './model_cache/locks.js';
import {ModelCache} from './model_cache/model_cache.js';
import {getManifestUrl} from './model_cache/model_manifest.js';
import {ModelLoadProgress} from './model_cache/model_source.js';
import {ControlledSource, FakeCacheStorage, FakeLockManager, FakeStorageBucketManager, FakeStorageManager, flush, streamOf, testData} from './model_cache/testing/fakes.js';
import {ReadableStreamDataStreamWrapper, ReadableStreamDataStreamWrapperInterface} from './readable_stream_data_stream_wrapper.js';
import {createStreamingModelAssets, modelToStream, withModelAssets} from './stream_utils.js';
import {LiteRtLmWasm, ModelAssets, ReadableStreamDataStream} from './wasm_binding_types.js';

function createMockWasm(): LiteRtLmWasm {
  return {
    HEAPU8: new Uint8Array(1024),
    ReadableStreamDataStream: {
      create: jasmine.createSpy('create').and.returnValue(
          jasmine.createSpyObj<ReadableStreamDataStream>(
              'DataStream', ['delete'])),
    },
    ModelAssets: {
      createStreaming: jasmine.createSpy('createStreaming')
                           .and.returnValue(jasmine.createSpyObj<ModelAssets>(
                               'ModelAssets', ['delete'])),
    },
  } as unknown as LiteRtLmWasm;
}

/** Returns the wrapper that was passed to C++. */
function getStreamWrapper(wasm: LiteRtLmWasm):
    ReadableStreamDataStreamWrapperInterface {
  return (wasm.ReadableStreamDataStream.create as jasmine.Spy)
      .calls.mostRecent()
      .args[0];
}

describe('stream_utils', () => {
  it('converts a Blob to a ReadableStream', async () => {
    const blob = new Blob([new Uint8Array([1, 2, 3, 4])]);
    const stream = await modelToStream(blob);
    expect(stream).toBeDefined();
    const reader = stream.getReader();
    const result = await reader.read();
    expect(result.value).toEqual(new Uint8Array([1, 2, 3, 4]));
  });

  it('returns an existing ReadableStream unchanged', async () => {
    const existingStream = new ReadableStream<Uint8Array>({
      start(controller) {
        controller.enqueue(new Uint8Array([9, 8, 7]));
        controller.close();
      },
    });
    const stream = await modelToStream(existingStream);
    expect(stream).toBe(existingStream);
  });

  it('fetches a ModelSource with its access token', async () => {
    const fetchSpy = spyOn(globalThis, 'fetch')
                         .and.resolveTo(new Response(new Uint8Array([5, 6])));

    const stream = await modelToStream(
        {url: 'https://example.com/model.litertlm', accessToken: 'token'});

    expect(fetchSpy).toHaveBeenCalledOnceWith(
        'https://example.com/model.litertlm', {
          credentials: 'same-origin',
          headers: {'Authorization': 'Bearer token'},
        });
    const result = await stream.getReader().read();
    expect(result.value).toEqual(new Uint8Array([5, 6]));
  });

  it('rejects unresolved hf:// URIs', async () => {
    const fetchSpy = spyOn(globalThis, 'fetch');

    await expectAsync(modelToStream({url: 'hf://org/repo'}))
        .toBeRejectedWithError(/resolveHuggingFaceModel/);
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it('creates streaming ModelAssets and manages cleanup', async () => {
    const blob = new Blob([new Uint8Array([1, 2, 3])]);
    const cleanup = new Cleanup();
    const mockDataStream =
        jasmine.createSpyObj<ReadableStreamDataStream>('DataStream', ['delete']);
    const mockModelAssets =
        jasmine.createSpyObj<ModelAssets>('ModelAssets', ['delete']);
    const mockWasm = {
      HEAPU8: new Uint8Array(64),
      ReadableStreamDataStream: {
        create: jasmine.createSpy('create').and.returnValue(mockDataStream),
      },
      ModelAssets: {
        createStreaming: jasmine.createSpy('createStreaming')
                             .and.returnValue(mockModelAssets),
      },
    } as unknown as LiteRtLmWasm;

    const {modelAssets, cleanupModelAssets} =
        await createStreamingModelAssets(blob, mockWasm, cleanup);
    expect(modelAssets).toBe(mockModelAssets);
    // A Blob is read with random access instead of as a stream.
    expect(mockWasm.ReadableStreamDataStream.create)
        .toHaveBeenCalledWith(jasmine.any(BlobDataStreamWrapper));
    expect(mockWasm.ModelAssets.createStreaming)
        .toHaveBeenCalledWith(mockDataStream);

    // Calling cleanupModelAssets deletes only the ModelAssets wrapper, leaving
    // the underlying DataStream alive until cleanup.run() is called.
    cleanupModelAssets();
    expect(mockModelAssets.delete).toHaveBeenCalledTimes(1);
    expect(mockDataStream.delete).not.toHaveBeenCalled();

    cleanup.run();
    expect(mockModelAssets.delete).toHaveBeenCalledTimes(1);
    expect(mockDataStream.delete).toHaveBeenCalledTimes(1);
  });

  describe('withModelAssets', () => {
    const MODEL_URL = 'https://example.com/model.litertlm';
    const FIXTURE_URL = '/testdata/test_embedding_external_weights.litertlm';
    /** A real `.litertlm` file, which the model cache needs. */
    let model: Uint8Array<ArrayBuffer>;
    let caches: FakeCacheStorage;
    let locks: FakeLockManager;
    let fetchSpy:
        jasmine.Spy<(url: string, init?: RequestInit) => Promise<Response>>;
    let cache: ModelCache;
    let wasm: LiteRtLmWasm;
    let cleanup: Cleanup;

    async function cachedData(): Promise<Uint8Array|undefined> {
      const blob = await cache.get({url: MODEL_URL});
      return blob && new Uint8Array(await blob.arrayBuffer());
    }

    beforeAll(async () => {
      const response = await fetch(FIXTURE_URL);
      expect(response.ok).toBeTrue();
      model = new Uint8Array(await response.arrayBuffer());
    });

    beforeEach(() => {
      resetModelCacheStateForTesting();
      caches = new FakeCacheStorage();
      locks = new FakeLockManager();
      fetchSpy = jasmine.createSpy('fetch');
      setCacheEnvironmentForTesting({
        caches,
        locks,
        storage: new FakeStorageManager(),
        storageBuckets: undefined,
        fetch: fetchSpy,
        baseUrl: MODEL_URL,
      });
      cache = createCacheApiModelCache();
      wasm = createMockWasm();
      cleanup = new Cleanup();
    });

    afterEach(() => {
      cleanup.run();
      setCacheEnvironmentForTesting();
      resetModelCacheStateForTesting();
    });

    it('reads a cached model as a Blob under a shared lock', async () => {
      await cache.put({url: MODEL_URL}, new Blob([model]));
      let modeWhileUsing: LockMode|undefined;

      const result = await withModelAssets(
          MODEL_URL, wasm, cleanup, {modelCache: cache}, async assets => {
            modeWhileUsing = locks.heldMode(getModelLockName(MODEL_URL));
            return assets.modelAssets;
          });

      expect(result).toBe((wasm.ModelAssets.createStreaming as jasmine.Spy)
                              .calls.mostRecent()
                              .returnValue);
      expect(getStreamWrapper(wasm)).toEqual(jasmine.any(BlobDataStreamWrapper));
      expect(fetchSpy).not.toHaveBeenCalled();
      expect(modeWhileUsing).toBe('shared');
      await flush();
      expect(locks.heldMode(getModelLockName(MODEL_URL))).toBeUndefined();
    });

    it('downloads and caches a model that is not cached', async () => {
      fetchSpy.and.callFake(
          async () => new Response(streamOf(model, 64 * 1024)));

      await withModelAssets(
          {url: MODEL_URL}, wasm, cleanup, {modelCache: cache}, async () => {
            const wrapper = getStreamWrapper(wasm);
            expect(wrapper).toEqual(
                jasmine.any(ReadableStreamDataStreamWrapper));
            expect(await wrapper.readAndDiscard(0, 0, 16)).toEqual({});
          });

      expect(wasm.HEAPU8.subarray(0, 16)).toEqual(model.subarray(0, 16));
      expect(await cachedData()).toEqual(model);
    });

    it('stores the whole model when only part of it is read', async () => {
      fetchSpy.and.callFake(
          async () => new Response(streamOf(model, 64 * 1024)));

      // C++ only reads part of the model, and keeps the stream open.
      await withModelAssets(
          MODEL_URL, wasm, cleanup, {modelCache: cache}, async () => {
            await getStreamWrapper(wasm).readAndDiscard(0, 0, 8);
          });

      expect(await cachedData()).toEqual(model);
    });

    it('aborts the cache write if creating the engine fails', async () => {
      const source = new ControlledSource();
      fetchSpy.and.callFake(
          async () => new Response(
              source.stream,
              {headers: {'Content-Length': String(model.length)}}));

      await expectAsync(withModelAssets(
                            MODEL_URL, wasm, cleanup, {modelCache: cache},
                            async () => {
                              const read = getStreamWrapper(wasm)
                                               .readAndDiscard(0, 0, 16);
                              source.enqueue(model.slice(0, 16));
                              await read;
                              throw new Error('engine failed');
                            }))
          .toBeRejectedWithError('engine failed');

      expect(await cachedData()).toBeUndefined();
      await flush();
      expect(locks.heldMode(getModelLockName(MODEL_URL))).toBeUndefined();
    });

    it('does not cache with modelCache: false', async () => {
      fetchSpy.and.callFake(async () => new Response(streamOf(testData(16))));

      await withModelAssets(
          MODEL_URL, wasm, cleanup, {modelCache: false}, async () => {
            expect(getStreamWrapper(wasm))
                .toEqual(jasmine.any(ReadableStreamDataStreamWrapper));
          });

      expect(locks.requests).toEqual([]);
      expect((await caches.open('litertlm-models')).entries.size).toBe(0);
    });

    it('does not cache by default without Storage Buckets', async () => {
      fetchSpy.and.callFake(async () => new Response(streamOf(testData(16))));

      await withModelAssets(MODEL_URL, wasm, cleanup, {}, async () => {});

      expect(locks.requests).toEqual([]);
    });

    it('caches by default with Storage Buckets', async () => {
      const storageBuckets = new FakeStorageBucketManager();
      setCacheEnvironmentForTesting({
        caches,
        locks,
        storageBuckets,
        storage: new FakeStorageManager(),
        fetch: fetchSpy,
        baseUrl: MODEL_URL,
      });
      fetchSpy.and.callFake(
          async () => new Response(streamOf(model, 64 * 1024)));

      await withModelAssets(MODEL_URL, wasm, cleanup, {}, async () => {});

      const bucketCache = await storageBuckets.buckets.get('litertlm-models')!
                              .caches.open('litertlm-models');
      expect(bucketCache.entries.has(getManifestUrl(MODEL_URL))).toBeTrue();
    });

    it('reports progress reading a cached model', async () => {
      await cache.put({url: MODEL_URL}, new Blob([model]));
      const progress: ModelLoadProgress[] = [];

      await withModelAssets(
          MODEL_URL, wasm, cleanup, {
            modelCache: cache,
            onModelLoadProgress: p => {
              progress.push(p);
            },
          },
          async () => {
            const wrapper = getStreamWrapper(wasm);
            await wrapper.readAndDiscard(0, 0, 10);
            await wrapper.readAndPreserve(0, 10, 6);
          });

      const cacheProgress = {
        source: 'cache' as const,
        cacheName: 'litertlm-models',
      };
      const totalBytes = model.length;
      expect(progress).toEqual([
        {...cacheProgress, loadedBytes: 0, totalBytes},
        {...cacheProgress, loadedBytes: 10, totalBytes},
        {...cacheProgress, loadedBytes: 16, totalBytes},
      ]);
    });

    it('fails reads once the signal is aborted', async () => {
      const controller = new AbortController();

      await withModelAssets(
          new Blob([testData(16)]), wasm, cleanup, {signal: controller.signal},
          async () => {
            const wrapper = getStreamWrapper(wasm);
            expect(await wrapper.readAndDiscard(0, 0, 8)).toEqual({});

            controller.abort(new Error('stop'));

            expect(await wrapper.readAndDiscard(0, 8, 8)).toEqual({
              error: new Error('stop'),
            });
          });
    });

    it('cancels a stalled ReadableStream read when the signal aborts',
       async () => {
         const source = new ControlledSource();
         const controller = new AbortController();

         await withModelAssets(
             source.stream, wasm, cleanup, {signal: controller.signal},
             async () => {
               const wrapper = getStreamWrapper(wasm);
               const pendingRead = wrapper.readAndDiscard(0, 0, 8);
               await flush();

               controller.abort(new Error('stop'));

               expect(await pendingRead).toEqual({
                 error: new Error('stop'),
               });
               expect(source.cancelled).toBeTrue();
             });
       });

    it('closes the underlying stream when reading after signal is aborted',
       async () => {
         const source = new ControlledSource();
         const controller = new AbortController();

         await withModelAssets(
             source.stream, wasm, cleanup, {signal: controller.signal},
             async () => {
               const wrapper = getStreamWrapper(wasm);
               controller.abort(new Error('stop'));

               expect(await wrapper.readAndDiscard(0, 0, 8)).toEqual({
                 error: new Error('stop'),
               });
               expect(source.cancelled).toBeTrue();
             });
       });

    it('closes the underlying stream and cleans up abort listeners on close()',
       async () => {
         const source = new ControlledSource();
         const controller = new AbortController();

         await withModelAssets(
             source.stream, wasm, cleanup, {signal: controller.signal},
             async () => {
               const wrapper = getStreamWrapper(wasm);
               const pendingRead = wrapper.readAndDiscard(0, 0, 8);
               await flush();
               wrapper.close();
               expect(source.cancelled).toBeTrue();
               void pendingRead.catch(() => {});
             });
       });

    it('rejects if the signal is already aborted', async () => {
      const controller = new AbortController();
      controller.abort(new Error('stop'));
      const use = jasmine.createSpy('use');

      const loading = withModelAssets(
          MODEL_URL, wasm, cleanup,
          {modelCache: cache, signal: controller.signal}, use);

      await expectAsync(loading).toBeRejectedWithError('stop');
      await expectAsync(withModelAssets(
                            new Blob([testData(16)]), wasm, cleanup,
                            {signal: controller.signal}, use))
          .toBeRejectedWithError('stop');
      expect(fetchSpy).not.toHaveBeenCalled();
      expect(use).not.toHaveBeenCalled();
    });
  });
});
