/**
 * Copyright 2026 The ODML Authors.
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

import {ActivationDataType, Backend, type CachedModelInfo, Engine, type EngineConfig, getOrLoadGlobalLiteRtLm, GpuArtisanConfig, LiteRtLm, type ModelCache, type ModelSource, ResolvedModelInput, resolveModel, SpeculativeDecodingMode} from '@litert-lm/core';
import {EngineFake} from '@litert-lm/core/testing';

import {buildGpuBackendConfig, CORE_GPU_ARTISAN_DEFAULTS, formatFetchModelError, formatModelLoadError, inferCustomModelFromCacheKey, ModelLoaderService, suppressKnownWasmWarnings} from './model_loader_service.js';
import {getModelKey, SettingsStore} from './settings_store.js';

interface FakeModelCache extends ModelCache {
  get: jasmine.Spy<ModelCache['get']>;
  put: jasmine.Spy<ModelCache['put']>;
  list: jasmine.Spy<NonNullable<ModelCache['list']>>;
  delete: jasmine.Spy<NonNullable<ModelCache['delete']>>;
  clear: jasmine.Spy<NonNullable<ModelCache['clear']>>;
}

function createFakeModelCache(
    entries: CachedModelInfo[] = []): FakeModelCache {
  const stored = new Map<string, {info: CachedModelInfo; blob: Blob}>();
  for (const info of entries) {
    stored.set(info.key, {
      info,
      blob: new Blob([new Uint8Array(Math.min(info.size, 8))]),
    });
  }
  return {
    name: 'litertlm-models',
    get: jasmine.createSpy('get').and.callFake(async (source: ModelSource) => {
      const key = source.cacheKey ?? source.sha256 ?? source.url;
      return stored.get(key)?.blob;
    }),
    put: jasmine.createSpy('put').and.callFake(
        async (source: ModelSource, data: ReadableStream<Uint8Array>|Blob) => {
          const key = source.cacheKey ?? source.sha256 ?? source.url;
          const blob = data instanceof Blob ? data : new Blob();
          stored.set(key, {
            info: {
              key,
              url: source.url,
              sha256: source.sha256,
              size: source.size ?? blob.size,
              storedAt: new Date(),
            },
            blob,
          });
        }),
    list: jasmine.createSpy('list').and.callFake(
        async () => Array.from(stored.values(), entry => entry.info)),
    delete: jasmine.createSpy('delete').and.callFake(
        async (source: ModelSource|string) => {
          const key = typeof source === 'string' ?
              source :
              (source.cacheKey ?? source.sha256 ?? source.url);
          return stored.delete(key);
        }),
    clear: jasmine.createSpy('clear').and.callFake(async () => {
      stored.clear();
    }),
  };
}

describe('ModelLoaderService', () => {
  let settingsStore: SettingsStore;
  let modelLoader: ModelLoaderService;
  let fakeModelCache: FakeModelCache;

  let fakeEngineCreate: typeof Engine.create;
  let fakeLoadWasm: typeof getOrLoadGlobalLiteRtLm;

  beforeEach(() => {
    settingsStore = new SettingsStore(() => {});
    fakeModelCache = createFakeModelCache();
    fakeEngineCreate = async (settings, hint) => {
      return await EngineFake.create(settings, hint);
    };
    fakeLoadWasm = async () => ({} as LiteRtLm);
    modelLoader = new ModelLoaderService(
        () => {}, (msg: string) => {}, undefined, fakeEngineCreate,
        fakeLoadWasm, resolveModel, () => fakeModelCache);
  });

  afterEach(() => {
    window.localStorage.clear();
  });

  it('initializes neatly', () => {
    expect(modelLoader.isModelLoading).toBeFalse();
    expect(modelLoader.cachedModels.size).toBe(0);
  });

  it('aborts active downloads neatly', () => {
    const mockAbort = jasmine.createSpy('abort');
    const MOCK_ABORT_CONTROLLER = {abort: mockAbort} as unknown as
        AbortController;

    modelLoader.downloadAbortController = MOCK_ABORT_CONTROLLER;
    modelLoader.cancelDownload();

    expect(modelLoader.isDownloadAborted).toBeTrue();
    expect(mockAbort).toHaveBeenCalled();
  });

  it('updates cache size correctly from ModelCache.list()', async () => {
    let updateCalled = false;
    fakeModelCache = createFakeModelCache([
      {
        key: 'https://example.com/model1.litertlm',
        url: 'https://example.com/model1.litertlm',
        size: 1024,
      },
      {
        key: 'https://example.com/model2.litertlm',
        url: 'https://example.com/model2.litertlm',
        size: 2048,
      },
    ]);
    modelLoader = new ModelLoaderService(
        () => {
          updateCalled = true;
        },
        (msg: string) => {}, undefined, fakeEngineCreate, fakeLoadWasm,
        resolveModel, () => fakeModelCache);

    await modelLoader.updateCacheSize();

    expect(fakeModelCache.list).toHaveBeenCalled();
    expect(modelLoader.cachedModels.get('https://example.com/model1.litertlm'))
        .toBe(1024);
    expect(modelLoader.cachedModels.get('https://example.com/model2.litertlm'))
        .toBe(2048);
    expect(updateCalled).toBeTrue();
  });

  it('cleans up legacy Cache API entries and localStorage URL map once without deleting the cache',
     async () => {
       window.localStorage.setItem(
           'litertlm-hf-model-urls', JSON.stringify({'hf://a/b': 'https://x'}));
       const win = window as unknown as Record<string, unknown>;
       const originalCaches = win['caches'];
       const legacyReq =
           new Request('https://example.com/old-whole-file.litertlm');
       const legacyCache = {
         keys: jasmine.createSpy('keys').and.resolveTo([legacyReq]),
         delete: jasmine.createSpy('delete').and.resolveTo(true),
       };
       const cachesStub = {
         has: jasmine.createSpy('has').and.resolveTo(true),
         open: jasmine.createSpy('open').and.resolveTo(legacyCache),
         delete: jasmine.createSpy('delete').and.resolveTo(true),
       };
       win['caches'] = cachesStub;
       try {
         await modelLoader.updateCacheSize();
         // Second call should not touch legacy caches again.
         await modelLoader.updateCacheSize();

         expect(window.localStorage.getItem('litertlm-hf-model-urls'))
             .toBeNull();
         expect(cachesStub.has).toHaveBeenCalledOnceWith('litertlm-models');
         expect(cachesStub.delete).not.toHaveBeenCalled();
         expect(legacyCache.delete).toHaveBeenCalledOnceWith(legacyReq);
       } finally {
         win['caches'] = originalCaches;
       }
     });

  it('skips deleting anything when default legacy cache is empty', async () => {
    const win = window as unknown as Record<string, unknown>;
    const originalCaches = win['caches'];
    const legacyCache = {
      keys: jasmine.createSpy('keys').and.resolveTo([]),
      delete: jasmine.createSpy('delete').and.resolveTo(true),
    };
    const cachesStub = {
      has: jasmine.createSpy('has').and.resolveTo(true),
      open: jasmine.createSpy('open').and.resolveTo(legacyCache),
      delete: jasmine.createSpy('delete').and.resolveTo(true),
    };
    win['caches'] = cachesStub;
    try {
      await modelLoader.updateCacheSize();

      expect(cachesStub.delete).not.toHaveBeenCalled();
      expect(legacyCache.delete).not.toHaveBeenCalled();
    } finally {
      win['caches'] = originalCaches;
    }
  });

  it('preserves managed ModelCache entries if legacy default cache contains them',
     async () => {
       const win = window as unknown as Record<string, unknown>;
       const originalCaches = win['caches'];
       const legacyReq = new Request('https://example.com/old.litertlm');
       const managedReq = new Request(
           'https://litertlm-model-cache.invalid/model/k:abc');
       const legacyCache = {
         keys: jasmine.createSpy('keys').and.resolveTo([legacyReq, managedReq]),
         delete: jasmine.createSpy('delete').and.resolveTo(true),
       };
       const cachesStub = {
         has: jasmine.createSpy('has').and.resolveTo(true),
         open: jasmine.createSpy('open').and.resolveTo(legacyCache),
         delete: jasmine.createSpy('delete').and.resolveTo(true),
       };
       win['caches'] = cachesStub;
       try {
         await modelLoader.updateCacheSize();

         expect(cachesStub.delete).not.toHaveBeenCalled();
         expect(legacyCache.delete).toHaveBeenCalledOnceWith(legacyReq);
       } finally {
         win['caches'] = originalCaches;
       }
     });

  it('deletes model from cache when confirmed', async () => {
    spyOn(window, 'confirm').and.returnValue(true);
    const url = 'https://example.com/model1.litertlm';
    fakeModelCache = createFakeModelCache([{key: url, url, size: 1024}]);
    modelLoader = new ModelLoaderService(
        () => {}, () => {}, undefined, fakeEngineCreate, fakeLoadWasm,
        resolveModel, () => fakeModelCache);
    spyOn(modelLoader, 'updateCacheSize').and.resolveTo();

    const deleted = await modelLoader.deleteModelFromCache(url);

    expect(deleted).toBeTrue();
    expect(window.confirm).toHaveBeenCalled();
    expect(fakeModelCache.delete).toHaveBeenCalledOnceWith(url);
    expect(modelLoader.updateCacheSize).toHaveBeenCalled();
  });

  it('does not delete model if user cancels confirmation', async () => {
    spyOn(window, 'confirm').and.returnValue(false);

    const deleted = await modelLoader.deleteModelFromCache(
        'https://example.com/model1.litertlm');

    expect(deleted).toBeFalse();
    expect(fakeModelCache.delete).not.toHaveBeenCalled();
  });

  it('deletes entry matched by normalized targetKey even when entry.url differs',
     async () => {
       spyOn(window, 'confirm').and.returnValue(true);
       const rawPath = 'HTTPS://EXAMPLE.COM/model1.litertlm';
       const normalizedKey = 'https://example.com/model1.litertlm';
       fakeModelCache = createFakeModelCache([{
         key: normalizedKey,
         url: 'https://other.example/alias.litertlm',
         size: 1024,
       }]);
       modelLoader = new ModelLoaderService(
           () => {}, () => {}, undefined, fakeEngineCreate, fakeLoadWasm,
           resolveModel, () => fakeModelCache);
       spyOn(modelLoader, 'updateCacheSize').and.resolveTo();

       const deleted = await modelLoader.deleteModelFromCache(rawPath);

       expect(deleted).toBeTrue();
       expect(fakeModelCache.delete).toHaveBeenCalledOnceWith(normalizedKey);
     });

  it('falls back to deleting by targetKey and raw modelPath when cache has no list()',
     async () => {
       spyOn(window, 'confirm').and.returnValue(true);
       const rawPath = 'HTTPS://EXAMPLE.COM/model1.litertlm';
       const normalizedKey = 'https://example.com/model1.litertlm';
       const deleteSpy = jasmine.createSpy('delete').and.callFake(
           async (key: string) => key === rawPath);
       const noListCache: ModelCache = {
         name: 'no-list-cache',
         get: async () => undefined,
         put: async () => {},
         delete: deleteSpy,
       };
       modelLoader = new ModelLoaderService(
           () => {}, () => {}, undefined, fakeEngineCreate, fakeLoadWasm,
           resolveModel, () => noListCache);
       spyOn(modelLoader, 'updateCacheSize').and.resolveTo();

       const deleted = await modelLoader.deleteModelFromCache(rawPath);

       expect(deleted).toBeTrue();
       expect(deleteSpy.calls.allArgs()).toEqual([[normalizedKey], [rawPath]]);
     });

  it('clears all cache entries using ModelCache.clear() when available',
     async () => {
       spyOn(window, 'confirm').and.returnValue(true);
       fakeModelCache = createFakeModelCache([
         {
           key: 'sha-1',
           url: 'https://example.com/model1.litertlm',
           size: 1024,
         },
         {
           key: 'https://local-model/custom.litertlm',
           url: 'https://local-model/custom.litertlm',
           size: 2048,
         },
       ]);
       modelLoader = new ModelLoaderService(
           () => {}, () => {}, undefined, fakeEngineCreate, fakeLoadWasm,
           resolveModel, () => fakeModelCache);
       spyOn(modelLoader, 'updateCacheSize').and.resolveTo();

       const onDeleted = jasmine.createSpy('onDeleted');
       await modelLoader.clearAllCache(onDeleted);

       expect(window.confirm).toHaveBeenCalled();
       expect(fakeModelCache.clear).toHaveBeenCalledTimes(1);
       expect(fakeModelCache.delete).not.toHaveBeenCalled();
       expect(await fakeModelCache.list()).toEqual([]);
       expect(onDeleted).toHaveBeenCalled();
       expect(modelLoader.updateCacheSize).toHaveBeenCalled();
     });

  it('falls back to listing and deleting entries when ModelCache.clear() is absent',
     async () => {
       spyOn(window, 'confirm').and.returnValue(true);
       const baseCache = createFakeModelCache([
         {
           key: 'sha-1',
           url: 'https://example.com/model1.litertlm',
           size: 1024,
         },
         {
           key: 'https://local-model/custom.litertlm',
           url: 'https://local-model/custom.litertlm',
           size: 2048,
         },
       ]);
       const cacheWithoutClear: ModelCache = {
         name: baseCache.name,
         get: baseCache.get,
         put: baseCache.put,
         list: baseCache.list,
         delete: baseCache.delete,
       };
       modelLoader = new ModelLoaderService(
           () => {}, () => {}, undefined, fakeEngineCreate, fakeLoadWasm,
           resolveModel, () => cacheWithoutClear);
       spyOn(modelLoader, 'updateCacheSize').and.resolveTo();

       const onDeleted = jasmine.createSpy('onDeleted');
       await modelLoader.clearAllCache(onDeleted);

       expect(baseCache.delete).toHaveBeenCalledWith('sha-1');
       expect(baseCache.delete)
           .toHaveBeenCalledWith('https://local-model/custom.litertlm');
       expect(onDeleted).toHaveBeenCalled();
       expect(modelLoader.updateCacheSize).toHaveBeenCalled();
     });

  it('does not clear all cache if user cancels confirmation', async () => {
    spyOn(window, 'confirm').and.returnValue(false);

    const onDeleted = jasmine.createSpy('onDeleted');
    await modelLoader.clearAllCache(onDeleted);

    expect(fakeModelCache.clear).not.toHaveBeenCalled();
    expect(fakeModelCache.delete).not.toHaveBeenCalled();
    expect(onDeleted).not.toHaveBeenCalled();
  });

  it('re-runs legacy cache cleanup on clearAllCache after earlier cleanup',
     async () => {
       spyOn(window, 'confirm').and.returnValue(true);
       await modelLoader.updateCacheSize();
       window.localStorage.setItem(
           'litertlm-hf-model-urls', '{"hf://a/b":"https://example.com/x"}');

       await modelLoader.clearAllCache();

       expect(window.localStorage.getItem('litertlm-hf-model-urls')).toBeNull();
     });

  it('clears in-memory models and legacy cache on clearAllCache when no ModelCache exists',
     async () => {
       spyOn(window, 'confirm').and.returnValue(true);
       window.localStorage.setItem(
           'litertlm-hf-model-urls', '{"hf://a/b":"https://example.com/x"}');
       modelLoader = new ModelLoaderService(
           () => {}, () => {}, undefined, fakeEngineCreate, fakeLoadWasm,
           resolveModel, () => undefined);
       const file = new File([new Uint8Array([1, 2, 3])], 'local.litertlm');
       await modelLoader.importCustomModel(file);
       expect(modelLoader.cachedModels.size).toBe(1);

       const onDeleted = jasmine.createSpy('onDeleted');
       await modelLoader.clearAllCache(onDeleted);

       expect(modelLoader.cachedModels.size).toBe(0);
       expect(onDeleted).toHaveBeenCalledTimes(1);
       expect(window.localStorage.getItem('litertlm-hf-model-urls')).toBeNull();
     });

  it('loadModelWeights ignores overlapping calls', async () => {
    const createEngine = jasmine.createSpy('createEngine');
    modelLoader = new ModelLoaderService(
        () => {}, () => {}, undefined, createEngine, fakeLoadWasm,
        resolveModel, () => fakeModelCache);
    modelLoader.isModelLoading = true;
    await modelLoader.loadModelWeights(
        settingsStore.modelSettings, async () => {});
    expect(createEngine).not.toHaveBeenCalled();
  });

  it('loadModelWeights passes URL, modelCache, signal, and progress handler to Engine.create()',
     async () => {
       settingsStore.selectedModelPath = 'https://example.com/model.litertlm';
       const modelKey = getModelKey(settingsStore.selectedModelPath);
       const statuses: string[] = [];
       let capturedConfig!: EngineConfig;
       const createEngine = jasmine.createSpy('createEngine')
                                .and.callFake(async (config: EngineConfig) => {
                                  capturedConfig = config;
                                  config.onModelLoadProgress?.({
                                    source: 'network',
                                    loadedBytes: 500_000,
                                    totalBytes: 1_000_000,
                                  });
                                  expect(
                                      modelLoader.downloadProgresses.get(
                                          modelKey))
                                      .toBe(50);
                                  expect(modelLoader.downloadSpeeds.get(
                                             modelKey))
                                      .toBe('0.5 MB / 1.0 MB');
                                  config.onModelLoadProgress?.({
                                    source: 'network',
                                    loadedBytes: 1_000_000,
                                    totalBytes: 1_000_000,
                                  });
                                  return await EngineFake.create(config);
                                });
       modelLoader = new ModelLoaderService(
           () => {}, (msg: string) => {
             statuses.push(msg);
           }, undefined, createEngine, fakeLoadWasm, resolveModel,
           () => fakeModelCache);
       const updateCacheSizeSpy =
           spyOn(modelLoader, 'updateCacheSize').and.resolveTo();
       const onModelLoaded = jasmine.createSpy('onModelLoaded').and.resolveTo();

       await modelLoader.loadModelWeights(
           settingsStore.modelSettings, onModelLoaded);

       expect(capturedConfig.model).toBe('https://example.com/model.litertlm');
       expect(capturedConfig.modelCache).toBe(fakeModelCache);
       expect(capturedConfig.signal).toBeInstanceOf(AbortSignal);
       expect(statuses).toContain('Downloading weights (model.litertlm)...');
       expect(statuses).toContain('Compiling Model (model.litertlm)...');
       expect(updateCacheSizeSpy).toHaveBeenCalled();
       expect(modelLoader.engine).toBeDefined();
       expect(onModelLoaded).toHaveBeenCalled();
       expect(modelLoader.isModelLoading).toBeFalse();
       expect(modelLoader.downloadProgresses.has(modelKey)).toBeFalse();
     });

  it('loadModelWeights reports cached status when Engine.create() reads from cache',
     async () => {
       settingsStore.selectedModelPath = 'https://example.com/model.litertlm';
       const statuses: string[] = [];
       const createEngine = jasmine.createSpy('createEngine')
                                .and.callFake(async (config: EngineConfig) => {
                                  config.onModelLoadProgress?.({
                                    source: 'cache',
                                    cacheName: 'litertlm-models',
                                    loadedBytes: 250_000,
                                    totalBytes: 1_000_000,
                                  });
                                  return await EngineFake.create(config);
                                });
       modelLoader = new ModelLoaderService(
           () => {}, (msg: string) => {
             statuses.push(msg);
           }, undefined, createEngine, fakeLoadWasm, resolveModel,
           () => fakeModelCache);

       await modelLoader.loadModelWeights(
           settingsStore.modelSettings, async () => {});

       expect(statuses).toContain('Loading cached weights (model.litertlm)...');
       expect(modelLoader.engine).not.toBeNull();
     });

  it('passes modelCache: false when no default model cache is available',
     async () => {
       settingsStore.selectedModelPath = 'https://example.com/model.litertlm';
       const createEngine = jasmine.createSpy('createEngine')
                                .and.callFake(
                                    async (config: EngineConfig) =>
                                        await EngineFake.create(config));
       modelLoader = new ModelLoaderService(
           () => {}, () => {}, undefined, createEngine, fakeLoadWasm,
           resolveModel, () => undefined);

       await modelLoader.loadModelWeights(
           settingsStore.modelSettings, async () => {});

       expect(createEngine.calls.mostRecent().args[0].modelCache).toBeFalse();
     });

  it('loadModelWeights handles Engine.create() failure cleanly', async () => {
    settingsStore.selectedModelPath = 'https://example.com/model.litertlm';
    spyOn(console, 'error');
    let latestStatus = '';
    const createEngine = jasmine.createSpy('createEngine')
                             .and.rejectWith(new Error('HTTP 404 Not Found'));
    modelLoader = new ModelLoaderService(
        () => {}, (msg: string) => {
          latestStatus = msg;
        }, undefined, createEngine, fakeLoadWasm, resolveModel,
        () => fakeModelCache);

    const onModelLoaded = jasmine.createSpy('onModelLoaded').and.resolveTo();
    await modelLoader.loadModelWeights(
        settingsStore.modelSettings, onModelLoaded);

    expect(modelLoader.engine).toBeNull();
    expect(onModelLoaded).not.toHaveBeenCalled();
    expect(modelLoader.isModelLoading).toBeFalse();
    expect(latestStatus).toBe('Failed to load model: HTTP 404 Not Found');
  });

  it('surfaces actionable Hugging Face gated/private access error when Engine.create() fails with HTTP 401 and empty HTTP/2 statusText',
     async () => {
       const hfUrl =
           'https://huggingface.co/google/gemma-gated/resolve/main/model.litertlm';
       settingsStore.selectedModelPath = hfUrl;
       const updateStatus =
           jasmine.createSpy<(msg: string) => void>('updateStatus');
       const createEngine = jasmine.createSpy('createEngine')
                                .and.rejectWith(new Error(
                                    `Failed to fetch model file from ${hfUrl}: 401 `));
       modelLoader = new ModelLoaderService(
           () => {}, updateStatus, undefined, createEngine, fakeLoadWasm,
           resolveModel, () => fakeModelCache);
       spyOn(console, 'error');

       await modelLoader.loadModelWeights(
           settingsStore.modelSettings, async () => {});

       const status = updateStatus.calls.mostRecent().args[0];
       expect(modelLoader.engine).toBeNull();
       expect(modelLoader.isModelLoading).toBeFalse();
       expect(status).toContain('Failed to load model: Access denied (HTTP 401)');
       expect(status).toContain('Hugging Face');
       expect(status).toContain('gated or private');
       expect(status).toContain('Upload or Local Folder');
       expect(status).not.toContain('Failed to fetch model file from');
     });

  it('surfaces actionable Hugging Face gated/private access error when ModelCache is unavailable and Engine.create() fails with HTTP 401',
     async () => {
       const hfUrl =
           'https://huggingface.co/google/gemma-gated/resolve/main/model.litertlm';
       settingsStore.selectedModelPath = hfUrl;
       const updateStatus =
           jasmine.createSpy<(msg: string) => void>('updateStatus');
       const createEngine = jasmine.createSpy('createEngine')
                                .and.rejectWith(new Error(
                                    `Failed to fetch model file from ${hfUrl}: 401 `));
       modelLoader = new ModelLoaderService(
           () => {}, updateStatus, undefined, createEngine, fakeLoadWasm,
           resolveModel, () => undefined);
       spyOn(console, 'error');

       await modelLoader.loadModelWeights(
           settingsStore.modelSettings, async () => {});

       const status = updateStatus.calls.mostRecent().args[0];
       expect(createEngine.calls.mostRecent().args[0].modelCache).toBeFalse();
       expect(modelLoader.engine).toBeNull();
       expect(modelLoader.isModelLoading).toBeFalse();
       expect(status).toContain('Failed to load model: Access denied (HTTP 401)');
       expect(status).toContain('Hugging Face');
       expect(status).toContain('Upload or Local Folder');
     });

  it('formats core fetchModel 404, 500, 503, and empty-body errors cleanly in loadModelWeights',
     async () => {
       settingsStore.selectedModelPath = 'https://example.com/model.litertlm';
       const updateStatus =
           jasmine.createSpy<(msg: string) => void>('updateStatus');
       const createEngine = jasmine.createSpy('createEngine');
       modelLoader = new ModelLoaderService(
           () => {}, updateStatus, undefined, createEngine, fakeLoadWasm,
           resolveModel, () => fakeModelCache);
       spyOn(console, 'error');

       createEngine.and.rejectWith(new Error(
           'Failed to fetch model file from https://example.com/model.litertlm: 404 '));
       await modelLoader.loadModelWeights(
           settingsStore.modelSettings, async () => {});
       expect(updateStatus.calls.mostRecent().args[0])
           .toBe(
               'Failed to load model: Model file not found (HTTP 404). Check that the URL or repository path is valid.');

       createEngine.and.rejectWith(new Error(
           'Failed to fetch model file from https://example.com/model.litertlm: 500 '));
       await modelLoader.loadModelWeights(
           settingsStore.modelSettings, async () => {});
       expect(updateStatus.calls.mostRecent().args[0])
           .toBe('Failed to load model: HTTP 500');

       createEngine.and.rejectWith(new Error(
           'Failed to fetch model file from https://example.com/model.litertlm: 503 Service Unavailable'));
       await modelLoader.loadModelWeights(
           settingsStore.modelSettings, async () => {});
       expect(updateStatus.calls.mostRecent().args[0])
           .toBe('Failed to load model: HTTP 503 Service Unavailable');

       createEngine.and.rejectWith(new Error(
           'Failed to fetch model file from https://example.com/model.litertlm: 200 OK'));
       await modelLoader.loadModelWeights(
           settingsStore.modelSettings, async () => {});
       expect(updateStatus.calls.mostRecent().args[0])
           .toBe('Failed to load model: Model response body is empty.');
     });

  it('loadModelWeights handles user cancellation via AbortSignal', async () => {
    settingsStore.selectedModelPath = 'https://example.com/model.litertlm';
    spyOn(console, 'error');
    spyOn(console, 'log');
    let latestStatus = '';
    const createEngine = jasmine.createSpy('createEngine')
                             .and.callFake(async (config: EngineConfig) => {
                               modelLoader.cancelDownload();
                               expect(config.signal?.aborted).toBeTrue();
                               config.signal?.throwIfAborted();
                               return await EngineFake.create(config);
                             });
    modelLoader = new ModelLoaderService(
        () => {}, (msg: string) => {
          latestStatus = msg;
        }, undefined, createEngine, fakeLoadWasm, resolveModel,
        () => fakeModelCache);

    const onModelLoaded = jasmine.createSpy('onModelLoaded').and.resolveTo();
    await modelLoader.loadModelWeights(
        settingsStore.modelSettings, onModelLoaded);

    expect(modelLoader.engine).toBeNull();
    expect(onModelLoaded).not.toHaveBeenCalled();
    expect(modelLoader.isModelLoading).toBeFalse();
    expect(latestStatus).toBe('Model download cancelled by user.');
  });

  it('aborts signal on engine failure and blocks stale progress from overwriting a retry',
     async () => {
       const modelUrl = 'https://example.com/flaky-model.litertlm';
       settingsStore.selectedModelPath = modelUrl;
       const modelKey = getModelKey(modelUrl);

       let firstSignal!: AbortSignal;
       let firstOnProgress!: NonNullable<EngineConfig['onModelLoadProgress']>;
       let resolveSecondEngine!: () => void;
       const secondEngineReady = new Promise<void>(resolve => {
         resolveSecondEngine = resolve;
       });

       let attempt = 0;
       const flakyCreateEngine: typeof Engine.create = async (opts) => {
         attempt++;
         if (attempt === 1) {
           firstSignal = opts.signal!;
           firstOnProgress = opts.onModelLoadProgress!;
           firstOnProgress({
             source: 'network',
             loadedBytes: 10,
             totalBytes: 100,
           });
           throw new Error('WASM OOM mid-download');
         }
         opts.onModelLoadProgress?.({
           source: 'network',
           loadedBytes: 12,
           totalBytes: 100,
         });
         await secondEngineReady;
         return await EngineFake.create(opts);
       };

       modelLoader = new ModelLoaderService(
           () => {}, () => {}, undefined, flakyCreateEngine, fakeLoadWasm,
           resolveModel, () => fakeModelCache);
       spyOn(console, 'error');

       await modelLoader.loadModelWeights(
           settingsStore.modelSettings, async () => {});

       expect(firstSignal.aborted).toBeTrue();
       expect(modelLoader.isModelLoading).toBeFalse();
       expect(modelLoader.downloadAbortController).toBeNull();
       expect(modelLoader.downloadProgresses.has(modelKey)).toBeFalse();

       // Stale progress while idle must not repopulate downloadProgresses.
       firstOnProgress({source: 'network', loadedBytes: 80, totalBytes: 100});
       expect(modelLoader.downloadProgresses.has(modelKey)).toBeFalse();

       // Stale progress while load #2 is in flight must not clobber load #2.
       const load2 = modelLoader.loadModelWeights(
           settingsStore.modelSettings, async () => {});
       await new Promise(resolve => setTimeout(resolve, 0));
       expect(modelLoader.downloadProgresses.get(modelKey)).toBe(12);

       firstOnProgress({source: 'network', loadedBytes: 90, totalBytes: 100});
       expect(modelLoader.downloadProgresses.get(modelKey)).toBe(12);

       resolveSecondEngine();
       await load2;
       expect(modelLoader.engine).not.toBeNull();
       expect(modelLoader.isModelLoading).toBeFalse();
     });

  describe('with hf:// models', () => {
    const HF_REPO = 'litert-community/gemma-4-E2B-it-litert-lm';
    const HF_URI = `hf://${HF_REPO}`;
    const OLD_SHA = '11'.repeat(32);
    const NEW_SHA = '22'.repeat(32);
    const OLD_URL =
        `https://huggingface.co/${HF_REPO}/resolve/0ld/gemma-4-E2B-it-gpu.litertlm`;
    const NEW_URL =
        `https://huggingface.co/${HF_REPO}/resolve/new/gemma-4-E2B-it-gpu.litertlm`;
    let fakeResolve: jasmine.Spy<typeof resolveModel>;
    let createEngineSpy: jasmine.Spy<typeof Engine.create>;

    beforeEach(() => {
      settingsStore.selectedModelPath = HF_URI;
      fakeResolve = jasmine.createSpy('resolveModel').and.callFake(async () => {
        const source: ModelSource = {url: NEW_URL, size: 3, sha256: NEW_SHA};
        return {
          model: source,
          huggingFace: {
            source,
            repo: HF_REPO,
            revision: 'web',
            commit: 'new',
            path: 'gemma-4-E2B-it-gpu.litertlm',
          },
        };
      });
      createEngineSpy =
          jasmine.createSpy('createEngine')
              .and.callFake(
                  async (config: EngineConfig) =>
                      await EngineFake.create(config));
      fakeModelCache = createFakeModelCache();
      modelLoader = new ModelLoaderService(
          () => {}, () => {}, undefined, createEngineSpy, fakeLoadWasm,
          fakeResolve, () => fakeModelCache);
    });

    it('resolves hf:// URI and passes resolved ModelSource to Engine.create()',
       async () => {
         await modelLoader.loadModelWeights(
             settingsStore.modelSettings, async () => {});

         expect(fakeResolve)
             .toHaveBeenCalledOnceWith(
                 HF_URI, {signal: jasmine.any(AbortSignal)});
         expect(createEngineSpy.calls.mostRecent().args[0].model).toEqual({
           url: NEW_URL,
           size: 3,
           sha256: NEW_SHA,
         });
         expect(modelLoader.engine).not.toBeNull();
       });

    it('reports a cached built-in hf:// model under its hf:// URI', async () => {
      fakeModelCache = createFakeModelCache([{
        key: NEW_SHA,
        url: NEW_URL,
        sha256: NEW_SHA,
        size: 3,
        hfRepo: HF_REPO,
        hfPath: 'gemma-4-E2B-it-gpu.litertlm',
        hfRevision: 'new',
      }]);
      modelLoader = new ModelLoaderService(
          () => {}, () => {}, undefined, createEngineSpy, fakeLoadWasm,
          fakeResolve, () => fakeModelCache);

      await modelLoader.updateCacheSize();

      expect(modelLoader.cachedModels).toEqual(new Map([[HF_URI, 3]]));
    });

    it('keeps non-built-in Hugging Face models keyed by URL rather than hf:// URI',
       async () => {
         const customUrl =
             'https://huggingface.co/custom-org/custom-repo/resolve/abc/model.litertlm';
         fakeModelCache = createFakeModelCache([{
           key: NEW_SHA,
           url: customUrl,
           sha256: NEW_SHA,
           size: 5,
           hfRepo: 'custom-org/custom-repo',
           hfPath: 'model.litertlm',
           hfRevision: 'abc',
         }]);
         modelLoader = new ModelLoaderService(
             () => {}, () => {}, undefined, createEngineSpy, fakeLoadWasm,
             fakeResolve, () => fakeModelCache);

         await modelLoader.updateCacheSize();

         expect(modelLoader.cachedModels).toEqual(new Map([[customUrl, 5]]));
       });

    it('prunes superseded revisions of a built-in hf:// model once the new revision is cached',
       async () => {
         fakeModelCache = createFakeModelCache([{
           key: OLD_SHA,
           url: OLD_URL,
           sha256: OLD_SHA,
           size: 3,
           storedAt: new Date(1000),
           hfRepo: HF_REPO,
           hfPath: 'gemma-4-E2B-it-gpu.litertlm',
           hfRevision: '0ld',
         }]);
         createEngineSpy.and.callFake(async (config: EngineConfig) => {
           // Simulate Engine.create() storing the new revision in the cache.
           const source = config.model as ModelSource;
           await fakeModelCache.put(source, new Blob([new Uint8Array(3)]));
           return await EngineFake.create(config);
         });
         modelLoader = new ModelLoaderService(
             () => {}, () => {}, undefined, createEngineSpy, fakeLoadWasm,
             fakeResolve, () => fakeModelCache);

         await modelLoader.loadModelWeights(
             settingsStore.modelSettings, async () => {});

         expect(fakeModelCache.delete).toHaveBeenCalledOnceWith(OLD_SHA);
         expect(modelLoader.cachedModels).toEqual(new Map([[HF_URI, 3]]));
       });

    it('still completes model load and calls onModelLoaded if pruning fails',
       async () => {
         fakeModelCache = createFakeModelCache([{
           key: OLD_SHA,
           url: OLD_URL,
           sha256: OLD_SHA,
           size: 3,
           storedAt: new Date(1000),
           hfRepo: HF_REPO,
           hfPath: 'gemma-4-E2B-it-gpu.litertlm',
           hfRevision: '0ld',
         }]);
         (fakeModelCache.delete as jasmine.Spy)
             .and.rejectWith(new Error('Cache delete failed'));
         createEngineSpy.and.callFake(async (config: EngineConfig) => {
           const source = config.model as ModelSource;
           await fakeModelCache.put(source, new Blob([new Uint8Array(3)]));
           return await EngineFake.create(config);
         });
         const warnSpy = spyOn(console, 'warn');
         const onModelLoaded = jasmine.createSpy('onModelLoaded').and.resolveTo();
         modelLoader = new ModelLoaderService(
             () => {}, () => {}, undefined, createEngineSpy, fakeLoadWasm,
             fakeResolve, () => fakeModelCache);

         await modelLoader.loadModelWeights(
             settingsStore.modelSettings, onModelLoaded);

         expect(modelLoader.engine).not.toBeNull();
         expect(onModelLoaded).toHaveBeenCalledTimes(1);
         expect(warnSpy).toHaveBeenCalledWith(
             'Failed to prune superseded Hugging Face model revisions:',
             jasmine.any(Error));
       });

    it('does not prune old revision if the new revision was not cached or old revision is pinned',
       async () => {
         fakeModelCache = createFakeModelCache([{
           key: OLD_SHA,
           url: OLD_URL,
           sha256: OLD_SHA,
           size: 3,
           storedAt: new Date(1000),
           hfRepo: HF_REPO,
           hfPath: 'gemma-4-E2B-it-gpu.litertlm',
           hfRevision: '0ld',
         }]);
         // Case 1: Engine.create() succeeds without caching the new revision
         // (e.g. disk quota exceeded). Old revision must be kept.
         modelLoader = new ModelLoaderService(
             () => {}, () => {}, undefined, createEngineSpy, fakeLoadWasm,
             fakeResolve, () => fakeModelCache);
         await modelLoader.loadModelWeights(
             settingsStore.modelSettings, async () => {});
         expect(fakeModelCache.delete).not.toHaveBeenCalled();

         // Case 2: New revision IS cached, but OLD_URL is pinned as a custom
         // model. Both must remain.
         modelLoader.isPinnedCustomUrl = (url: string) => url === OLD_URL;
         createEngineSpy.and.callFake(async (config: EngineConfig) => {
           const source = config.model as ModelSource;
           await fakeModelCache.put(source, new Blob([new Uint8Array(3)]));
           return await EngineFake.create(config);
         });
         await modelLoader.loadModelWeights(
             settingsStore.modelSettings, async () => {});
         expect(fakeModelCache.delete).not.toHaveBeenCalled();
         expect(modelLoader.cachedModels).toEqual(new Map([
           [OLD_URL, 3],
           [HF_URI, 3],
         ]));
       });

    it('falls back to the most recently cached revision when offline',
       async () => {
         fakeModelCache = createFakeModelCache([
           {
             key: OLD_SHA,
             url: OLD_URL,
             sha256: OLD_SHA,
             size: 3,
             storedAt: new Date(1000),
             hfRepo: HF_REPO,
             hfPath: 'gemma-4-E2B-it-gpu.litertlm',
             hfRevision: '0ld',
           },
           {
             key: NEW_SHA,
             url: NEW_URL,
             sha256: NEW_SHA,
             size: 5,
             storedAt: new Date(2000),
             hfRepo: HF_REPO,
             hfPath: 'gemma-4-E2B-it-gpu.litertlm',
             hfRevision: 'new',
           },
         ]);
         fakeResolve.and.rejectWith(new TypeError('Failed to fetch'));
         spyOn(console, 'warn');
         modelLoader = new ModelLoaderService(
             () => {}, () => {}, undefined, createEngineSpy, fakeLoadWasm,
             fakeResolve, () => fakeModelCache);

         await modelLoader.loadModelWeights(
             settingsStore.modelSettings, async () => {});

         expect(createEngineSpy.calls.mostRecent().args[0].model).toEqual({
           url: NEW_URL,
           sha256: NEW_SHA,
           size: 5,
           cacheKey: NEW_SHA,
         });
         expect(modelLoader.engine).not.toBeNull();
       });

    it('matches subdirectory paths when falling back to cached hf:// entries via URL',
       async () => {
         const subUrl =
             `https://huggingface.co/${HF_REPO}/resolve/abc123/sub/my%20model.litertlm`;
         fakeModelCache = createFakeModelCache([{
           key: NEW_SHA,
           url: subUrl,
           sha256: NEW_SHA,
           size: 7,
           storedAt: new Date(3000),
         }]);
         fakeResolve.and.rejectWith(new TypeError('Failed to fetch'));
         spyOn(console, 'warn');
         settingsStore.selectedModelPath =
             `hf://${HF_REPO}@abc123/sub/my model.litertlm`;
         modelLoader = new ModelLoaderService(
             () => {}, () => {}, undefined, createEngineSpy, fakeLoadWasm,
             fakeResolve, () => fakeModelCache);

         await modelLoader.loadModelWeights(
             settingsStore.modelSettings, async () => {});

         expect(createEngineSpy.calls.mostRecent().args[0].model).toEqual({
           url: subUrl,
           sha256: NEW_SHA,
           size: 7,
           cacheKey: NEW_SHA,
         });
       });

    it('fails if the model cannot be looked up and was never cached',
       async () => {
         fakeResolve.and.rejectWith(new TypeError('Failed to fetch'));
         spyOn(console, 'error');

         await modelLoader.loadModelWeights(
             settingsStore.modelSettings, async () => {});

         expect(createEngineSpy).not.toHaveBeenCalled();
         expect(modelLoader.engine).toBeNull();
         expect(modelLoader.isModelLoading).toBeFalse();
       });

    it('surfaces gated hf:// resolution and download access errors cleanly',
       async () => {
         const updateStatus =
             jasmine.createSpy<(msg: string) => void>('updateStatus');
         modelLoader = new ModelLoaderService(
             () => {}, updateStatus, undefined, createEngineSpy, fakeLoadWasm,
             fakeResolve, () => fakeModelCache);
         spyOn(console, 'error');
         const hfAccessError = new Error(
             'Couldn\'t access hf://litert-community/gemma-4-E2B-it-litert-lm@web: 403 . The repo may not exist, or it may be private or gated, which needs the access token of a user who can access it (e.g. from Sign in with Hugging Face).');
         fakeResolve.and.rejectWith(hfAccessError);

         await modelLoader.loadModelWeights(
             settingsStore.modelSettings, async () => {});

         expect(modelLoader.engine).toBeNull();
         expect(updateStatus.calls.mostRecent().args[0])
             .toBe(
                 'Failed to load model: Access denied (HTTP 403): this Hugging Face model may be gated or private and requires authentication or access approval. Sign in on Hugging Face to download the .litertlm file and load it via Upload or Local Folder.');
       });

    it('deletes the cached entry of a hf:// model by its cache key',
       async () => {
         fakeModelCache = createFakeModelCache([{
           key: NEW_SHA,
           url: NEW_URL,
           sha256: NEW_SHA,
           size: 3,
           hfRepo: HF_REPO,
           hfPath: 'gemma-4-E2B-it-gpu.litertlm',
           hfRevision: 'new',
         }]);
         modelLoader = new ModelLoaderService(
             () => {}, () => {}, undefined, createEngineSpy, fakeLoadWasm,
             fakeResolve, () => fakeModelCache);
         spyOn(window, 'confirm').and.returnValue(true);
         spyOn(modelLoader, 'updateCacheSize').and.resolveTo();

         expect(await modelLoader.deleteModelFromCache(HF_URI)).toBeTrue();
         expect(fakeModelCache.delete).toHaveBeenCalledOnceWith(NEW_SHA);
       });

    it('deletes the default models\' old files during updateCacheSize',
       async () => {
         const oldDefault =
             'https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it-web.litertlm';
         fakeModelCache = createFakeModelCache([
           {key: oldDefault, url: oldDefault, size: 100},
         ]);
         modelLoader = new ModelLoaderService(
             () => {}, () => {}, undefined, createEngineSpy, fakeLoadWasm,
             fakeResolve, () => fakeModelCache);

         await modelLoader.updateCacheSize();

         expect(fakeModelCache.delete).toHaveBeenCalledOnceWith(oldDefault);
         expect(modelLoader.cachedModels.size).toBe(0);
       });
  });

  it('encodes special characters in uploaded filenames and infers display metadata from cache keys',
     async () => {
       spyOn(modelLoader, 'updateCacheSize').and.resolveTo();

       const file = new File(
           ['weights'], 'my model #1?.litertlm',
           {type: 'application/octet-stream'});
       const imported = await modelLoader.importCustomModel(file);

       expect(imported.path)
           .toBe('https://local-model/my%20model%20%231%3F.litertlm');
       expect(imported.filename).toBe('my model #1?.litertlm');
       expect(imported.name).toBe('my model #1?');
       expect(fakeModelCache.put)
           .toHaveBeenCalledOnceWith(
               {url: imported.path}, file, jasmine.anything());

       expect(inferCustomModelFromCacheKey(imported.path, 6_910_000_000))
           .toEqual({
             name: 'my model #1?',
             filename: 'my model #1?.litertlm',
             path: imported.path,
             size: '6.91 GB',
           });
       expect(inferCustomModelFromCacheKey(
                  'https://huggingface.co/litert-community/SmolLM3-3B/resolve/c0ffee/SmolLM3-3B.litertlm',
                  2_500_000_000))
           .toEqual({
             name: 'SmolLM3-3B',
             filename: 'SmolLM3-3B.litertlm',
             path:
                 'https://huggingface.co/litert-community/SmolLM3-3B/resolve/c0ffee/SmolLM3-3B.litertlm',
             size: '2.50 GB',
           });
     });

  it('imports custom model into ModelCache and refreshes cache size',
     async () => {
       spyOn(modelLoader, 'updateCacheSize').and.resolveTo();

       const file = new File(
           ['model data'], 'custom-model.litertlm',
           {type: 'application/octet-stream'});
       const customModel = await modelLoader.importCustomModel(file);

       expect(customModel.path)
           .toBe('https://local-model/custom-model.litertlm');
       expect(customModel.name).toBe('custom-model');
       expect(customModel.filename).toBe('custom-model.litertlm');
       expect(customModel.size).toBe('10 B');
       expect(fakeModelCache.put)
           .toHaveBeenCalledOnceWith(
               {url: customModel.path}, file, jasmine.anything());
       expect(modelLoader.updateCacheSize).toHaveBeenCalled();
     });

  it('falls back to in-memory storage for imported models when no ModelCache is available',
     async () => {
       const createEngine = jasmine.createSpy('createEngine')
                                .and.callFake(
                                    async (config: EngineConfig) =>
                                        await EngineFake.create(config));
       modelLoader = new ModelLoaderService(
           () => {}, () => {}, undefined, createEngine, fakeLoadWasm,
           resolveModel, () => undefined);

       const file = new File(
           ['model data'], 'custom-model.litertlm',
           {type: 'application/octet-stream'});
       const imported = await modelLoader.importCustomModel(file);
       expect(modelLoader.cachedModels.get(imported.path)).toBe(10);

       settingsStore.selectedModelPath = imported.path;
       await modelLoader.loadModelWeights(
           settingsStore.modelSettings, async () => {});
       expect(createEngine.calls.mostRecent().args[0].model).toBe(file);

       spyOn(window, 'confirm').and.returnValue(true);
       expect(await modelLoader.deleteModelFromCache(imported.path)).toBeTrue();
       expect(modelLoader.cachedModels.has(imported.path)).toBeFalse();
     });

  describe('addRemoteModel', () => {
    let fakeResolve: jasmine.Spy<typeof resolveModel>;
    let latestStatus: string;

    beforeEach(() => {
      latestStatus = '';
      fakeResolve = jasmine.createSpy('resolveModel')
                        .and.callFake(async model => ({model}));
      modelLoader = new ModelLoaderService(
          () => {}, (msg: string) => {
            latestStatus = msg;
          }, undefined, fakeEngineCreate, fakeLoadWasm, fakeResolve);
    });

    function resolvedHuggingFaceModel(
        repo: `${string}/${string}`, path: string): ResolvedModelInput {
      const source = {
        url: `https://huggingface.co/${repo}/resolve/c0ffee/${path}`,
        size: 2_500_000_000,
        sha256: 'ab'.repeat(32),
      };
      return {
        model: source,
        huggingFace: {source, repo, revision: 'main', commit: 'c0ffee', path},
      };
    }

    it('pins a Hugging Face repo to the file it resolves to', async () => {
      fakeResolve.and.resolveTo(resolvedHuggingFaceModel(
          'litert-community/SmolLM3-3B', 'SmolLM3-3B.litertlm'));

      const model =
          await modelLoader.addRemoteModel(' litert-community/SmolLM3-3B ');

      expect(fakeResolve)
          .toHaveBeenCalledOnceWith('hf://litert-community/SmolLM3-3B');
      expect(model).toEqual({
        name: 'SmolLM3-3B',
        filename: 'SmolLM3-3B.litertlm',
        path:
            'https://huggingface.co/litert-community/SmolLM3-3B/resolve/c0ffee/SmolLM3-3B.litertlm',
        size: '2.50 GB',
      });
      expect(latestStatus).toBe('Added SmolLM3-3B.');
    });

    it('names a model after its repo and file', async () => {
      fakeResolve.and.resolveTo(
          resolvedHuggingFaceModel('org/repo', 'repo_int4.litertlm'));
      expect((await modelLoader.addRemoteModel('org/repo')).name)
          .toBe('repo (repo_int4)');

      fakeResolve.and.resolveTo(
          resolvedHuggingFaceModel('org/repo', 'model.litertlm'));
      expect((await modelLoader.addRemoteModel('org/repo')).name)
          .toBe('repo');
    });

    it('adds a URL as is', async () => {
      const model = await modelLoader.addRemoteModel(
          'https://example.com/models/my-model.litertlm');

      expect(model).toEqual({
        name: 'my-model',
        filename: 'my-model.litertlm',
        path: 'https://example.com/models/my-model.litertlm',
        size: '',
      });
    });

    it('rejects text that is not a model reference', async () => {
      spyOn(console, 'error');

      await expectAsync(modelLoader.addRemoteModel('not a model'))
          .toBeRejectedWithError(/isn't a URL or a Hugging Face repo/);
      expect(fakeResolve).not.toHaveBeenCalled();
      expect(latestStatus).toMatch(/^Failed to add model: /);
    });

    it('shows resolution errors in the status', async () => {
      spyOn(console, 'error');
      fakeResolve.and.rejectWith(new Error('no revision named main exists'));

      await expectAsync(modelLoader.addRemoteModel('org/repo'))
          .toBeRejectedWithError('no revision named main exists');
      expect(latestStatus)
          .toBe('Failed to add model: no revision named main exists');
    });

    it('maps gated Hugging Face 401/403 and HTTP resolution errors to actionable status',
       async () => {
         spyOn(console, 'error');
         const hfAccessError = new Error(
             'Couldn\'t access hf://google/gated-model@main: 401 . The repo may not exist, or it may be private or gated, which needs the access token of a user who can access it (e.g. from Sign in with Hugging Face).');
         fakeResolve.and.rejectWith(hfAccessError);

         await expectAsync(modelLoader.addRemoteModel('google/gated-model'))
             .toBeRejectedWithError(
                 /Couldn't access hf:\/\/google\/gated-model@main/);
         expect(latestStatus)
             .toBe(
                 'Failed to add model: Access denied (HTTP 401): this Hugging Face model may be gated or private and requires authentication or access approval. Sign in on Hugging Face to download the .litertlm file and load it via Upload or Local Folder.');

         // When Hugging Face returns X-Error-Message instead of a numeric status.
         const hfHeaderAccessError = new Error(
             'Couldn\'t access hf://google/gated-model@main/my model.litertlm: Access to model google/gated-model is restricted. You must have access to it.. The repo may not exist, or it may be private or gated, which needs the access token of a user who can access it (e.g. from Sign in with Hugging Face).');
         fakeResolve.and.rejectWith(hfHeaderAccessError);

         await expectAsync(modelLoader.addRemoteModel('google/gated-model'))
             .toBeRejectedWithError(
                 /Couldn't access hf:\/\/google\/gated-model@main/);
         expect(latestStatus)
             .toBe(
                 'Failed to add model: Access denied: this Hugging Face model may be gated or private and requires authentication or access approval. Sign in on Hugging Face to download the .litertlm file and load it via Upload or Local Folder.');

         // Non-401/403 HTTP status from core's resolve error (e.g. 404/500 with
         // empty HTTP/2 statusText, including URIs whose file path has spaces).
         fakeResolve.and.rejectWith(new Error(
             'Couldn\'t resolve hf://google/missing@main/my model.litertlm: 404 '));
         await expectAsync(modelLoader.addRemoteModel('google/missing'))
             .toBeRejected();
         expect(latestStatus)
             .toBe(
                 'Failed to add model: Model file not found (HTTP 404). Check that the URL or repository path is valid.');
       });

    it('handles non-Error rejection values in addRemoteModel cleanly',
       async () => {
         spyOn(console, 'error');
         fakeResolve.and.rejectWith('network unreachable');

         await expectAsync(modelLoader.addRemoteModel('org/repo'))
             .toBeRejectedWith('network unreachable');
         expect(latestStatus).toBe('Failed to add model: network unreachable');
       });
  });

  it('keys models by their normalized URL', () => {
    expect(getModelKey('https://local-model/my model.litertlm'))
        .toBe('https://local-model/my%20model.litertlm');
    expect(getModelKey('local-dir://dir/model.litertlm'))
        .toBe('local-dir://dir/model.litertlm');
    expect(getModelKey('not a url')).toBe('not a url');
  });

  it('loadModelWeights fails if local model is not in cache', async () => {
    settingsStore.selectedModelPath =
        'https://local-model/missing-model.litertlm';
    spyOn(console, 'error');
    const createEngine = jasmine.createSpy('createEngine');
    modelLoader = new ModelLoaderService(
        () => {}, () => {}, undefined, createEngine, fakeLoadWasm, resolveModel,
        () => fakeModelCache);

    const onModelLoaded = jasmine.createSpy('onModelLoaded').and.resolveTo();

    await modelLoader.loadModelWeights(
        settingsStore.modelSettings, onModelLoaded);

    expect(fakeModelCache.get)
        .toHaveBeenCalledOnceWith(
            {url: 'https://local-model/missing-model.litertlm'});
    expect(createEngine).not.toHaveBeenCalled();
    expect(modelLoader.engine).toBeNull();
    expect(onModelLoaded).not.toHaveBeenCalled();
    expect(modelLoader.isModelLoading).toBeFalse();
  });

  it('loadModelWeights loads local model from cache when present', async () => {
    const localUrl = 'https://local-model/uploaded.litertlm';
    settingsStore.selectedModelPath = localUrl;
    fakeModelCache = createFakeModelCache([
      {key: localUrl, url: localUrl, size: 128},
    ]);
    const createEngine = jasmine.createSpy('createEngine')
                             .and.callFake(
                                 async (config: EngineConfig) =>
                                     await EngineFake.create(config));
    modelLoader = new ModelLoaderService(
        () => {}, () => {}, undefined, createEngine, fakeLoadWasm, resolveModel,
        () => fakeModelCache);

    await modelLoader.loadModelWeights(
        settingsStore.modelSettings, async () => {});

    expect(fakeModelCache.get).toHaveBeenCalledOnceWith({url: localUrl});
    expect(createEngine.calls.mostRecent().args[0].model).toBe(localUrl);
    expect(modelLoader.engine).not.toBeNull();
  });

  it('loadModelWeights loads from local directory', async () => {
    settingsStore.selectedModelPath = 'local-dir://gemma.litertlm';

    const mockFile = new File(
        ['model data'], 'gemma.litertlm', {type: 'application/octet-stream'});
    const mockLocalDirService =
        jasmine.createSpyObj('LocalDirectoryService', ['getFile']);
    mockLocalDirService.getFile.and.resolveTo(mockFile);

    const createEngine = jasmine.createSpy('createEngine')
                             .and.callFake(
                                 async (config: EngineConfig) =>
                                     await EngineFake.create(config));
    modelLoader = new ModelLoaderService(
        () => {}, (msg: string) => {}, mockLocalDirService, createEngine,
        fakeLoadWasm, resolveModel, () => fakeModelCache);

    const onModelLoaded = jasmine.createSpy('onModelLoaded').and.resolveTo();

    await modelLoader.loadModelWeights(
        settingsStore.modelSettings, onModelLoaded);

    expect(mockLocalDirService.getFile)
        .toHaveBeenCalledWith('local-dir://gemma.litertlm');
    expect(createEngine.calls.mostRecent().args[0].model).toBe(mockFile);
    expect(modelLoader.engine).toBeDefined();
    expect(onModelLoaded).toHaveBeenCalled();
    expect(modelLoader.isModelLoading).toBeFalse();
  });

  it('loadModelWeights resolves local-dir file before loadWasm and engine.close',
     async () => {
       settingsStore.selectedModelPath = 'local-dir://gemma.litertlm';
       const callOrder: string[] = [];
       const mockFile = new File(
           ['model data'], 'gemma.litertlm', {type: 'application/octet-stream'});
       const mockLocalDirService =
           jasmine.createSpyObj('LocalDirectoryService', ['getFile']);
       mockLocalDirService.getFile.and.callFake(async () => {
         callOrder.push('getFile');
         return mockFile;
       });
       const trackingLoadWasm = jasmine.createSpy('loadWasm').and.callFake(
           async () => {
             callOrder.push('loadWasm');
             return await fakeLoadWasm();
           });
       const createEngine = jasmine.createSpy('createEngine')
                                .and.callFake(
                                    async (config: EngineConfig) =>
                                        await EngineFake.create(config));
       modelLoader = new ModelLoaderService(
           () => {}, () => {}, mockLocalDirService, createEngine,
           trackingLoadWasm, resolveModel, () => fakeModelCache);
       const existingEngine = {
         close: jasmine.createSpy('close').and.callFake(async () => {
           callOrder.push('engine.close');
         }),
       };
       modelLoader.engine = existingEngine as unknown as typeof modelLoader.engine;

       await modelLoader.loadModelWeights(
           settingsStore.modelSettings, async () => {});

       expect(callOrder).toEqual(['getFile', 'loadWasm', 'engine.close']);
     });

  it('loadModelWeights re-issues local-dir status after cold Wasm load',
     async () => {
       settingsStore.selectedModelPath = 'local-dir://gemma.litertlm';
       const statuses: string[] = [];
       let statusAtCreateEngine = '';
       const mockFile = new File(
           ['model data'], 'gemma.litertlm', {type: 'application/octet-stream'});
       const mockLocalDirService =
           jasmine.createSpyObj('LocalDirectoryService', ['getFile']);
       mockLocalDirService.getFile.and.resolveTo(mockFile);
       const createEngine = jasmine.createSpy('createEngine')
                                .and.callFake(async (config: EngineConfig) => {
                                  statusAtCreateEngine =
                                      statuses[statuses.length - 1] ?? '';
                                  return await EngineFake.create(config);
                                });
       modelLoader = new ModelLoaderService(
           () => {}, (msg: string) => statuses.push(msg), mockLocalDirService,
           createEngine, fakeLoadWasm, resolveModel, () => fakeModelCache);

       await modelLoader.loadModelWeights(
           settingsStore.modelSettings, async () => {});

       expect(statuses).toContain('Loading LiteRT WASM runtime...');
       expect(statusAtCreateEngine)
           .toBe('Loading local directory model gemma.litertlm...');
     });

  it('loadModelWeights keeps existing engine when local-dir permission is denied',
     async () => {
       settingsStore.selectedModelPath = 'local-dir://gemma.litertlm';
       const mockLocalDirService =
           jasmine.createSpyObj('LocalDirectoryService', ['getFile']);
       mockLocalDirService.getFile.and.rejectWith(
           new Error('Permission denied to access local directory.'));
       modelLoader = new ModelLoaderService(
           () => {}, () => {}, mockLocalDirService,
           async (config: EngineConfig) => await EngineFake.create(config),
           fakeLoadWasm, resolveModel, () => fakeModelCache);
       const existingEngine = {close: jasmine.createSpy('close')};
       modelLoader.engine = existingEngine as unknown as typeof modelLoader.engine;

       await expectAsync(modelLoader.loadModelWeights(
                             settingsStore.modelSettings, async () => {}))
           .toBeResolved();

       expect(existingEngine.close).not.toHaveBeenCalled();
       expect(modelLoader.engine).toBe(
           existingEngine as unknown as typeof modelLoader.engine);
     });

  describe('needsModelReload', () => {
    it('returns true when engine is null', () => {
      modelLoader.engine = null;
      expect(modelLoader.needsModelReload(settingsStore.modelSettings))
          .toBeTrue();
    });

    it('returns false after successful load', async () => {
      settingsStore.selectedModelPath = 'https://example.com/model.litertlm';
      settingsStore.contextLength = 2048;
      settingsStore.topK = 32;

      await modelLoader.loadModelWeights(
          settingsStore.modelSettings, async () => {});

      expect(modelLoader.needsModelReload(settingsStore.modelSettings))
          .toBeFalse();
    });

    it('returns true when selectedModelPath changes', async () => {
      settingsStore.selectedModelPath = 'https://example.com/model.litertlm';
      await modelLoader.loadModelWeights(
          settingsStore.modelSettings, async () => {});

      expect(modelLoader.needsModelReload(settingsStore.modelSettings))
          .toBeFalse();

      settingsStore.selectedModelPath =
          'https://example.com/different.litertlm';
      expect(modelLoader.needsModelReload(settingsStore.modelSettings))
          .toBeTrue();
    });

    it('returns true when contextLength changes', async () => {
      settingsStore.selectedModelPath = 'https://example.com/model.litertlm';
      settingsStore.contextLength = 2048;
      await modelLoader.loadModelWeights(
          settingsStore.modelSettings, async () => {});

      expect(modelLoader.needsModelReload(settingsStore.modelSettings))
          .toBeFalse();

      settingsStore.contextLength = 4096;
      expect(modelLoader.needsModelReload(settingsStore.modelSettings))
          .toBeTrue();
    });

    it('returns true when topK changes under non-greedy sampler', async () => {
      settingsStore.selectedModelPath = 'https://example.com/model.litertlm';
      settingsStore.samplerType = 'top_k';
      settingsStore.topK = 32;
      await modelLoader.loadModelWeights(
          settingsStore.modelSettings, async () => {});

      expect(modelLoader.needsModelReload(settingsStore.modelSettings))
          .toBeFalse();

      settingsStore.topK = 64;
      expect(modelLoader.needsModelReload(settingsStore.modelSettings))
          .toBeTrue();
    });

    it('returns false when topK changes under greedy sampler', async () => {
      settingsStore.selectedModelPath = 'https://example.com/model.litertlm';
      settingsStore.samplerType = 'greedy';
      settingsStore.topK = 32;
      await modelLoader.loadModelWeights(
          settingsStore.modelSettings, async () => {});

      settingsStore.topK = 64;
      expect(modelLoader.needsModelReload(settingsStore.modelSettings))
          .toBeFalse();
    });

    it('returns true when switching from greedy to non-greedy with topK differing from default max_top_k',
       async () => {
         const createEngine = jasmine.createSpy('createEngine')
                                  .and.callFake(
                                      async (settings, hint) =>
                                          await EngineFake.create(
                                              settings, hint));
         modelLoader = new ModelLoaderService(
             () => {}, () => {}, undefined, createEngine, fakeLoadWasm,
             resolveModel, () => fakeModelCache);

         settingsStore.selectedModelPath = 'https://example.com/model.litertlm';
         settingsStore.samplerType = 'greedy';
         settingsStore.topK = 96;
         await modelLoader.loadModelWeights(
             settingsStore.modelSettings, async () => {});

         expect((createEngine.calls.mostRecent().args[0].backendConfig as
                 GpuArtisanConfig)
                    .max_top_k)
             .toBe(64);
         expect(modelLoader.needsModelReload(settingsStore.modelSettings))
             .toBeFalse();

         // Switching to Top-K keeps topK=96, which exceeds the engine's
         // loaded max_top_k=64 and therefore requires a reload.
         settingsStore.samplerType = 'top_k';
         expect(modelLoader.needsModelReload(settingsStore.modelSettings))
             .toBeTrue();

         await modelLoader.loadModelWeights(
             settingsStore.modelSettings, async () => {});
         expect((createEngine.calls.mostRecent().args[0].backendConfig as
                 GpuArtisanConfig)
                    .max_top_k)
             .toBe(96);
         expect(modelLoader.needsModelReload(settingsStore.modelSettings))
             .toBeFalse();

         // Switching back to Greedy (k=1) does not require a reload.
         settingsStore.samplerType = 'greedy';
         expect(modelLoader.needsModelReload(settingsStore.modelSettings))
             .toBeFalse();

         // Loading under Greedy at default topK=64 and switching to Top-K
         // already has effective max_top_k=64, so no reload is needed.
         settingsStore.topK = 64;
         await modelLoader.loadModelWeights(
             settingsStore.modelSettings, async () => {});
         settingsStore.samplerType = 'top_k';
         expect(modelLoader.needsModelReload(settingsStore.modelSettings))
             .toBeFalse();
       });
  });

  describe('engine settings', () => {
    let createEngine: jasmine.Spy<typeof Engine.create>;

    beforeEach(() => {
      createEngine = jasmine.createSpy('createEngine')
                         .and.callFake(
                             async (settings, hint) =>
                                 await EngineFake.create(settings, hint));
      modelLoader = new ModelLoaderService(
          () => {}, () => {}, undefined, createEngine, fakeLoadWasm,
          resolveModel, () => fakeModelCache);
      settingsStore.selectedModelPath = 'https://example.com/model.litertlm';
    });

    async function load() {
      await modelLoader.loadModelWeights(
          settingsStore.modelSettings, async () => {});
    }

    it('enables speculative decoding if it is enabled', async () => {
      settingsStore.enableSpeculativeDecoding = true;
      await load();

      expect(createEngine.calls.mostRecent().args[0].speculativeDecodingConfig)
          .toEqual({mode: SpeculativeDecodingMode.ADAPTIVE});
      expect(modelLoader.needsModelReload(settingsStore.modelSettings))
          .toBeFalse();

      settingsStore.enableSpeculativeDecoding = false;
      expect(modelLoader.needsModelReload(settingsStore.modelSettings))
          .toBeTrue();
    });

    it('does not enable speculative decoding if it is disabled', async () => {
      await load();

      expect(createEngine.calls.mostRecent().args[0].speculativeDecodingConfig)
          .toBeUndefined();

      settingsStore.enableSpeculativeDecoding = true;
      expect(modelLoader.needsModelReload(settingsStore.modelSettings))
          .toBeTrue();
    });

    it('wires experimental modality backends and activation precision into Engine.create and needsModelReload',
       async () => {
         // Default GPU settings: backend omitted for text auto-detection,
         // visionBackend & audioBackend = Backend.GPU, precision overrides omitted.
         await load();
         let callArgs = createEngine.calls.mostRecent().args[0];
         expect(callArgs.backend).toBeUndefined();
         expect(callArgs.visionBackend).toBe(Backend.GPU);
         expect(callArgs.audioBackend).toBe(Backend.GPU);
         expect(callArgs.activationDataType).toBeUndefined();
         expect(callArgs.visionActivationDataType).toBeUndefined();
         expect(callArgs.audioActivationDataType).toBeUndefined();

         // Changing any experimental backend or precision requires model reload.
         settingsStore.textPrecision = 'fp32';
         expect(modelLoader.needsModelReload(settingsStore.modelSettings))
             .toBeTrue();

         settingsStore.visionBackend = 'cpu';
         settingsStore.visionPrecision = 'fp16';  // ignored on CPU
         settingsStore.audioBackend = 'gpu';
         settingsStore.audioPrecision = 'fp16';
         await load();

         callArgs = createEngine.calls.mostRecent().args[0];
         expect(callArgs.backend).toBeUndefined();
         expect(callArgs.activationDataType).toBe(ActivationDataType.FLOAT32);
         expect(callArgs.visionBackend).toBe(Backend.CPU);
         expect(callArgs.visionActivationDataType).toBeUndefined();
         expect(callArgs.audioBackend).toBe(Backend.GPU);
         expect(callArgs.audioActivationDataType)
             .toBe(ActivationDataType.FLOAT16);
         expect(modelLoader.needsModelReload(settingsStore.modelSettings))
             .toBeFalse();

         // Non-GPU .litertlm with textBackend = 'cpu' passes Backend.CPU and
         // omits GPU Artisan config, maxNumImages, and text activationDataType.
         settingsStore.textBackend = 'cpu';
         expect(modelLoader.needsModelReload(settingsStore.modelSettings))
             .toBeTrue();
         await load();

         callArgs = createEngine.calls.mostRecent().args[0];
         expect(callArgs.backend).toBe(Backend.CPU);
         expect(callArgs.activationDataType).toBeUndefined();
         expect(callArgs.maxNumImages).toBeUndefined();
         expect(callArgs.backendConfig).toBeUndefined();

         // -gpu.litertlm models coerce textBackend back to GPU (backend omitted).
         settingsStore.selectedModelPath =
             'https://example.com/gemma-4-E2B-it-gpu.litertlm';
         await load();
         callArgs = createEngine.calls.mostRecent().args[0];
         expect(callArgs.backend).toBeUndefined();
         expect(callArgs.maxNumImages).toBe(8);

         // Turning Vision off on GPU text omits visionBackend and
         // visionActivationDataType, sets maxNumImages to 0 (overriding core's
         // default of 4), and triggers needsModelReload.
         settingsStore.visionBackend = 'off';
         settingsStore.visionPrecision = 'fp16';
         expect(modelLoader.needsModelReload(settingsStore.modelSettings))
             .toBeTrue();
         await load();
         callArgs = createEngine.calls.mostRecent().args[0];
         expect(callArgs.visionBackend).toBeUndefined();
         expect(callArgs.visionActivationDataType).toBeUndefined();
         expect(callArgs.maxNumImages).toBe(0);
         expect(callArgs.audioBackend).toBe(Backend.GPU);

         settingsStore.audioBackend = 'off';
         settingsStore.audioPrecision = 'fp32';
         expect(modelLoader.needsModelReload(settingsStore.modelSettings))
             .toBeTrue();
         await load();
         callArgs = createEngine.calls.mostRecent().args[0];
         expect(callArgs.visionBackend).toBeUndefined();
         expect(callArgs.audioBackend).toBeUndefined();
         expect(callArgs.audioActivationDataType).toBeUndefined();
         expect(modelLoader.needsModelReload(settingsStore.modelSettings))
             .toBeFalse();

         // Toggling useAutosizedRingbuffers updates backendConfig and triggers
         // needsModelReload.
         expect((callArgs.backendConfig as GpuArtisanConfig | undefined)
                    ?.use_autosized_ringbuffers)
             .toBeTrue();
         settingsStore.useAutosizedRingbuffers = false;
         expect(modelLoader.needsModelReload(settingsStore.modelSettings))
             .toBeTrue();
         await load();
         callArgs = createEngine.calls.mostRecent().args[0];
         expect(callArgs.backendConfig).toEqual({
           ...CORE_GPU_ARTISAN_DEFAULTS,
           num_decode_steps_per_sync: 3,
           use_autosized_ringbuffers: false,
         });
         expect(buildGpuBackendConfig(settingsStore.modelSettings)).toEqual({
           ...CORE_GPU_ARTISAN_DEFAULTS,
           num_decode_steps_per_sync: 3,
           use_autosized_ringbuffers: false,
         });
         expect(modelLoader.needsModelReload(settingsStore.modelSettings))
             .toBeFalse();
       });
  });

  describe('suppressKnownWasmWarnings', () => {
    it('suppresses mel_filterbank and GetProfileSummary warnings while keeping others', () => {
      const warnSpy = jasmine.createSpy('warn');
      const fakeConsole = {warn: warnSpy};

      suppressKnownWasmWarnings(fakeConsole);
      // Calling again should be idempotent.
      suppressKnownWasmWarnings(fakeConsole);

      fakeConsole.warn(
          'W1013 21:59:11.435000 2400640 mel_filterbank.cc:163] Missing 10 bands  starting at 0 in mel-frequency design. Perhaps too many channels or not enough frequency resolution in spectrum. (fft_length: 257 sample_rate: 16000 mel_channel_count: 128 lower_frequency_limit: 0 upper_frequency_limit: 8000');
      fakeConsole.warn(
          'W1013 21:59:09.739000 2400640 tasks.cc:612] Failed to get prefill profile summary: UNIMPLEMENTED: GetProfileSummary not implemented for backend: GpuArtisan\n=== Source Location Trace: ===\n./runtime/executor/llm_executor_base.h:250');
      fakeConsole.warn('Some legitimate warning message');

      expect(warnSpy).toHaveBeenCalledTimes(1);
      expect(warnSpy).toHaveBeenCalledWith('Some legitimate warning message');
    });
  });

  describe('formatModelLoadError', () => {
    it('surfaces actionable WebGPU / smaller-model guidance on CPU OOM or WASM trap without raw stack traces',
       () => {
         settingsStore.selectedModelPath =
             'https://example.com/large-standard.litertlm';
         settingsStore.textBackend = 'cpu';

         const oomErr = new Error(
             'RuntimeError: Aborted(OOM)\n    at wasm://wasm/00a1b2:0x1234\n    at Engine.create');
         expect(formatModelLoadError(oomErr, settingsStore))
             .toBe(
                 'Failed to load model: out of WASM memory on CPU. Switch backend to GPU in Experimental settings or try a smaller model (~1.5 GB or less).');

         // Plain Error (non-RuntimeError `name`) with Aborted(...) message.
         const abortedAssertionErr = new Error(
             'RuntimeError: Aborted(Assertion failed)\n    at wasm://wasm/00a1b2:0x5678\n    at Engine.create');
         expect(abortedAssertionErr.name).toBe('Error');
         expect(formatModelLoadError(abortedAssertionErr, settingsStore))
             .toBe(
                 'Failed to load model: WASM aborted while loading on CPU (likely out of WASM memory). Switch backend to GPU in Experimental settings or try a smaller model (~1.5 GB or less).');

         // Plain Error with word-ending WASM trap message.
         const boundsErr = new Error(
             'memory access out of bounds\n    at wasm://wasm/00a1b2:0x7777');
         expect(formatModelLoadError(boundsErr, settingsStore))
             .toContain('WASM aborted while loading on CPU');

         const trapErr = new Error(
             'unreachable\n    at wasm://wasm/00a1b2:0x9999');
         trapErr.name = 'RuntimeError';
         const trapMsg = formatModelLoadError(trapErr, settingsStore);
         expect(trapMsg).toContain('WASM aborted while loading on CPU');
         expect(trapMsg).toContain('Switch backend to GPU');
         expect(trapMsg).not.toContain('wasm://');

         // Non-OOM errors keep their concise first-line reason.
         const otherErr = new Error('HTTP 403 Forbidden\n    at fetch');
         expect(formatModelLoadError(otherErr, settingsStore))
             .toBe('Failed to load model: HTTP 403 Forbidden');
       });
  });

  describe('formatFetchModelError', () => {
    it('formats HTTP 401 and 403 on Hugging Face URLs with gated/private guidance',
       () => {
         const hf401 = formatFetchModelError(
             401, '',
             'https://huggingface.co/org/gated-model/resolve/main/model.litertlm');
         const hf403ShortHost = formatFetchModelError(
             403, '',
             'https://hf.co/org/gated-model/resolve/main/model.litertlm');
         const hfSubdomain = formatFetchModelError(
             403, 'Forbidden',
             'https://cdn-lfs.huggingface.co/repos/model.litertlm');
         const hfScheme =
             formatFetchModelError(401, '', 'hf://org/gated-model');

         expect(hf401).toBe(
             'Access denied (HTTP 401): this Hugging Face model may be gated or private and requires authentication or access approval. Sign in on Hugging Face to download the .litertlm file and load it via Upload or Local Folder.');
         expect(hf403ShortHost).toContain('Access denied (HTTP 403)');
         expect(hf403ShortHost).toContain('Hugging Face');
         expect(hfSubdomain).toContain('Access denied (HTTP 403)');
         expect(hfSubdomain).toContain('gated or private');
         expect(hfScheme).toContain('Access denied (HTTP 401)');
         expect(hfScheme).toContain('Hugging Face');
       });

    it('formats HTTP 401 and 403 on non-Hugging Face URLs without Hugging Face copy',
       () => {
         const nonHf401 = formatFetchModelError(
             401, '', 'https://example.com/private/model.litertlm');
         const lookalikeHost403 = formatFetchModelError(
             403, '', 'https://example.com/huggingface.co/model.litertlm');
         const invalidUrl401 = formatFetchModelError(401, '', 'not-a-valid-url');

         expect(nonHf401).toBe(
             'Access denied (HTTP 401): authentication or permission is required to download this model. Download the .litertlm file and load it locally via Upload or Local Folder.');
         expect(nonHf401).not.toContain('Hugging Face');
         expect(lookalikeHost403).toContain('Access denied (HTTP 403)');
         expect(lookalikeHost403).not.toContain('Hugging Face');
         expect(invalidUrl401).toContain('Access denied (HTTP 401)');
         expect(invalidUrl401).not.toContain('Hugging Face');
       });

    it('formats HTTP 404 with empty statusText cleanly', () => {
      const msg = formatFetchModelError(
          404, '',
          'https://huggingface.co/org/repo/resolve/main/missing.litertlm');

      expect(msg).toBe(
          'Model file not found (HTTP 404). Check that the URL or repository path is valid.');
    });

    it('formats HTTP 500 and 503 with empty or non-empty statusText without dangling colons',
       () => {
         const http500Empty = formatFetchModelError(
             500, '', 'https://example.com/model.litertlm');
         const http503Text = formatFetchModelError(
             503, 'Service Unavailable', 'https://example.com/model.litertlm');

         expect(http500Empty).toBe('HTTP 500');
         expect(http503Text).toBe('HTTP 503 Service Unavailable');
       });
  });
});
