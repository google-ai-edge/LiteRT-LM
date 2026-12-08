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

import {ActivationDataType, Backend, Engine, getOrLoadGlobalLiteRtLm, GpuArtisanConfig, LiteRtLm, ResolvedModelInput, resolveModel, SpeculativeDecodingMode} from '@litert-lm/core';
import {EngineFake} from '@litert-lm/core/testing';

import {buildGpuBackendConfig, CORE_GPU_ARTISAN_DEFAULTS, formatModelLoadError, inferBuiltInHfBackendSlot, inferCustomModelFromCacheKey, ModelLoaderService, suppressKnownWasmWarnings} from './model_loader_service.js';
import {getModelKey, SettingsStore} from './settings_store.js';

/** Returns a fake cache that has a 3-byte model. */
function fakeCache(): Cache {
  return {
    match: jasmine.createSpy().and.callFake(async () => ({
                                              headers: new Headers(
                                                  {'content-length': '3'}),
                                              body: new Blob([
                                                new Uint8Array([1, 2, 3])
                                              ]).stream(),
                                            })),
  } as unknown as Cache;
}

describe('ModelLoaderService', () => {
  let settingsStore: SettingsStore;
  let modelLoader: ModelLoaderService;

  let fakeEngineCreate: typeof Engine.create;
  let fakeLoadWasm: typeof getOrLoadGlobalLiteRtLm;

  beforeEach(() => {
    if (!(window as unknown as Record<string, unknown>)["caches"]) {
      (window as unknown as Record<string, unknown>)["caches"] = {
        open: async () => {},
        delete: async () => {},
      };
    }

    settingsStore = new SettingsStore(() => {});
    fakeEngineCreate = async (settings, hint) => {
      return await EngineFake.create(settings, hint);
    };
    fakeLoadWasm = async () => ({} as LiteRtLm);
    modelLoader = new ModelLoaderService(
        () => {}, (msg: string) => {}, undefined, fakeEngineCreate,
        fakeLoadWasm);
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

  it('updates cache size correctly', async () => {
    let updateCalled = false;
    modelLoader = new ModelLoaderService(() => {
      updateCalled = true;
    }, (msg: string) => {}, undefined, fakeEngineCreate, fakeLoadWasm);

    const mockCache = {
      keys: jasmine.createSpy().and.resolveTo([
        {url: 'https://example.com/model1.litertlm'},
        {url: 'https://example.com/model2.litertlm'}
      ]),
      match: jasmine.createSpy().and.callFake(async (req: {url: string}) => {
        if (req.url.includes('model1')) {
          return {headers: new Headers({'content-length': '1024'})};
        } else {
          return {
            headers: new Headers(),
            blob: async () => ({size: 2048}),
          };
        }
      })
    };
    spyOn(window.caches, 'open').and.resolveTo(mockCache as unknown as Cache);

    await modelLoader.updateCacheSize();

    expect(window.caches.open).toHaveBeenCalledWith('litertlm-models');
    expect(modelLoader.cachedModels.get('https://example.com/model1.litertlm'))
        .toBe(1024);
    expect(modelLoader.cachedModels.get('https://example.com/model2.litertlm'))
        .toBe(2048);
    expect(updateCalled).toBeTrue();
  });

  it('adds up the cached GPU and CPU variants of a model', async () => {
    window.localStorage.setItem('litertlm-hf-model-urls', JSON.stringify({
      'hf://org/model': 'https://hf.co/model-gpu.litertlm',
      'hf://org/model#backend=cpu': 'https://hf.co/model-cpu.litertlm',
    }));
    const mockCache = {
      keys: jasmine.createSpy().and.resolveTo([
        {url: 'https://hf.co/model-gpu.litertlm'},
        {url: 'https://hf.co/model-cpu.litertlm'},
      ]),
      match: jasmine.createSpy().and.callFake(
          async (req: {url: string}) => ({
            headers: new Headers({
              'content-length': req.url.includes('cpu') ? '200' : '100',
            }),
          })),
    };
    spyOn(window.caches, 'open').and.resolveTo(mockCache as unknown as Cache);

    await modelLoader.updateCacheSize();

    expect(modelLoader.cachedModels.get('hf://org/model')).toBe(300);
    window.localStorage.removeItem('litertlm-hf-model-urls');
  });

  it('deletes model from cache when confirmed', async () => {
    spyOn(window, 'confirm').and.returnValue(true);
    const mockCache = {delete: jasmine.createSpy().and.resolveTo(true)};
    spyOn(window.caches, 'open').and.resolveTo(mockCache as unknown as Cache);
    spyOn(modelLoader, 'updateCacheSize').and.resolveTo();

    const deleted = await modelLoader.deleteModelFromCache('model1.litertlm');

    expect(deleted).toBeTrue();
    expect(window.confirm).toHaveBeenCalled();
    expect(window.caches.open).toHaveBeenCalledWith('litertlm-models');
    expect(mockCache.delete).toHaveBeenCalledWith('model1.litertlm');
    expect(modelLoader.updateCacheSize).toHaveBeenCalled();
  });

  it('does not delete model if user cancels confirmation', async () => {
    spyOn(window, 'confirm').and.returnValue(false);
    spyOn(window.caches, 'open');

    const deleted = await modelLoader.deleteModelFromCache('model1.litertlm');

    expect(deleted).toBeFalse();
    expect(window.caches.open).not.toHaveBeenCalled();
  });

  it('clears all cache when confirmed', async () => {
    spyOn(window, 'confirm').and.returnValue(true);
    spyOn(window.caches, 'delete').and.resolveTo(true);
    spyOn(modelLoader, 'updateCacheSize').and.resolveTo();

    const onDeleted = jasmine.createSpy('onDeleted');
    await modelLoader.clearAllCache(onDeleted);

    expect(window.confirm).toHaveBeenCalled();
    expect(window.caches.delete).toHaveBeenCalledWith('litertlm-models');
    expect(onDeleted).toHaveBeenCalled();
    expect(modelLoader.updateCacheSize).toHaveBeenCalled();
  });

  it('does not clear all cache if user cancels confirmation', async () => {
    spyOn(window, 'confirm').and.returnValue(false);
    spyOn(window.caches, 'delete');

    const onDeleted = jasmine.createSpy('onDeleted');
    await modelLoader.clearAllCache(onDeleted);

    expect(window.caches.delete).not.toHaveBeenCalled();
    expect(onDeleted).not.toHaveBeenCalled();
  });

  it('loadModelWeights ignores overlapping calls', async () => {
    modelLoader.isModelLoading = true;
    spyOn(window.caches, 'open');
    await modelLoader.loadModelWeights(settingsStore.modelSettings, async () => {});
    expect(window.caches.open).not.toHaveBeenCalled();
  });

  it('loadModelWeights loads from cache if available', async () => {
    settingsStore.selectedModelPath = 'https://example.com/model.litertlm';

    const mockStream = new ReadableStream({
      start(controller) {
        controller.enqueue(new Uint8Array([1, 2, 3]));
        controller.close();
      }
    });

    const mockCache = {
      match: jasmine.createSpy().and.resolveTo({
        headers: new Headers({'content-length': '3'}),
        body: mockStream,
      })
    };
    spyOn(window.caches, 'open').and.resolveTo(mockCache as unknown as Cache);
    spyOn(window, 'fetch');

    const onModelLoaded = jasmine.createSpy('onModelLoaded').and.resolveTo();

    await modelLoader.loadModelWeights(settingsStore.modelSettings, onModelLoaded);

    expect(window.caches.open).toHaveBeenCalledWith('litertlm-models');
    expect(mockCache.match)
        .toHaveBeenCalledWith('https://example.com/model.litertlm');
    expect(window.fetch).not.toHaveBeenCalled();
    expect(modelLoader.engine).toBeDefined();
    expect(onModelLoaded).toHaveBeenCalled();
    expect(modelLoader.isModelLoading).toBeFalse();
  });

  it('loadModelWeights downloads model if not in cache', async () => {
    settingsStore.selectedModelPath = 'https://example.com/model.litertlm';

    const mockCache = {
      match: jasmine.createSpy().and.resolveTo(undefined),
      put: jasmine.createSpy().and.resolveTo()
    };
    spyOn(window.caches, 'open').and.resolveTo(mockCache as unknown as Cache);

    const mockStream = new ReadableStream({
      start(controller) {
        controller.enqueue(new Uint8Array([1, 2, 3]));
        controller.close();
      }
    });

    spyOn(window, 'fetch').and.resolveTo({
      ok: true,
      headers: new Headers({'content-length': '3'}),
      body: mockStream,
    } as unknown as Response);

    spyOn(modelLoader, 'updateCacheSize').and.resolveTo();

    const onModelLoaded = jasmine.createSpy('onModelLoaded').and.resolveTo();

    await modelLoader.loadModelWeights(settingsStore.modelSettings, onModelLoaded);

    expect(window.caches.open).toHaveBeenCalledWith('litertlm-models');
    expect(mockCache.match)
        .toHaveBeenCalledWith('https://example.com/model.litertlm');
    expect(window.fetch).toHaveBeenCalled();
    expect(mockCache.put).toHaveBeenCalled();
    expect(modelLoader.engine).toBeDefined();
    expect(onModelLoaded).toHaveBeenCalled();
    expect(modelLoader.isModelLoading).toBeFalse();
  });

  it('loadModelWeights handles fetch failure', async () => {
    settingsStore.selectedModelPath = 'https://example.com/model.litertlm';

    const mockCache = {match: jasmine.createSpy().and.resolveTo(undefined)};
    spyOn(window.caches, 'open').and.resolveTo(mockCache as unknown as Cache);

    spyOn(window, 'fetch')
        .and.resolveTo({ok: false, statusText: 'Not Found'} as unknown as Response);

    const onModelLoaded = jasmine.createSpy('onModelLoaded').and.resolveTo();

    await modelLoader.loadModelWeights(settingsStore.modelSettings, onModelLoaded);

    expect(window.fetch).toHaveBeenCalled();
    expect(modelLoader.engine).toBeNull();
    expect(onModelLoaded).not.toHaveBeenCalled();
    expect(modelLoader.isModelLoading).toBeFalse();
  });

  it('loadModelWeights fails cleanly when the response has no body',
     async () => {
       settingsStore.selectedModelPath = 'https://example.com/model.litertlm';
       let latestStatus = '';
       modelLoader = new ModelLoaderService(() => {}, (msg: string) => {
         latestStatus = msg;
       }, undefined, fakeEngineCreate, fakeLoadWasm);
       const mockCache = {match: jasmine.createSpy().and.resolveTo(undefined)};
       spyOn(window.caches, 'open').and.resolveTo(mockCache as unknown as Cache);
       spyOn(window, 'fetch').and.resolveTo(new Response(null));

       await modelLoader.loadModelWeights(
           settingsStore.modelSettings, async () => {});

       expect(modelLoader.engine).toBeNull();
       expect(latestStatus)
           .toBe('Failed to load model: Model response body is empty.');
     });

  it('loadModelWeights handles user cancellation', async () => {
    settingsStore.selectedModelPath = 'https://example.com/model.litertlm';

    const mockCache = {match: jasmine.createSpy().and.resolveTo(undefined)};
    spyOn(window.caches, 'open').and.resolveTo(mockCache as unknown as Cache);

    spyOn(window, 'fetch').and.rejectWith({name: 'AbortError'});

    let latestStatus = '';
    modelLoader =
        new ModelLoaderService(() => {}, (msg: string) => {
          latestStatus = msg;
        }, undefined, fakeEngineCreate, fakeLoadWasm);

    const onModelLoaded = jasmine.createSpy('onModelLoaded').and.resolveTo();

    await modelLoader.loadModelWeights(settingsStore.modelSettings, onModelLoaded);

    expect(window.fetch).toHaveBeenCalled();
    expect(modelLoader.engine).toBeNull();
    expect(onModelLoaded).not.toHaveBeenCalled();
    expect(modelLoader.isModelLoading).toBeFalse();
    expect(latestStatus).toBe('Model download cancelled by user.');
  });

  it('aborts orphaned fetch on engine failure, suppresses cache-abort quota error, and blocks stale progress from overwriting a retry',
     async () => {
       const modelUrl = 'https://example.com/flaky-model.litertlm';
       settingsStore.selectedModelPath = modelUrl;
       const modelKey = getModelKey(modelUrl);

       const statuses: string[] = [];
       let engineAttempt = 0;
       let resolveSecondEngine!: () => void;
       const secondEngineReady = new Promise<void>(resolve => {
         resolveSecondEngine = resolve;
       });

       let firstStreamController!:
           ReadableStreamDefaultController<Uint8Array>;
       let secondStreamController!:
           ReadableStreamDefaultController<Uint8Array>;
       let firstFetchSignal!: AbortSignal;
       let rejectFirstCachePut!: (reason?: unknown) => void;
       let firstCacheReader!: ReadableStreamDefaultReader<Uint8Array>;

       const mockCache = {
         match: jasmine.createSpy('match').and.resolveTo(undefined),
         put: jasmine.createSpy('put').and.callFake(
             (_url: string, res: Response) => {
               if (!firstCacheReader) {
                 firstCacheReader = res.body!.getReader();
                 return new Promise<void>((_resolve, reject) => {
                   rejectFirstCachePut = reject;
                 });
               }
               return Promise.resolve();
             }),
       };
       spyOn(window.caches, 'open').and.resolveTo(mockCache as unknown as Cache);

       let fetchAttempt = 0;
       spyOn(window, 'fetch').and.callFake(
           async (_input: RequestInfo|URL, init?: RequestInit) => {
             fetchAttempt++;
             if (fetchAttempt === 1) {
               firstFetchSignal = init!.signal!;
               const body = new ReadableStream<Uint8Array>({
                 start(controller) {
                   firstStreamController = controller;
                 },
               });
               return {
                 ok: true,
                 headers: new Headers({'content-length': '100'}),
                 body,
               } as unknown as Response;
             }
             const body = new ReadableStream<Uint8Array>({
               start(controller) {
                 secondStreamController = controller;
               },
             });
             return {
               ok: true,
               headers: new Headers({'content-length': '100'}),
               body,
             } as unknown as Response;
           });

       const flakyCreateEngine: typeof Engine.create = async (opts) => {
         engineAttempt++;
         const reader = (opts.model as ReadableStream<Uint8Array>).getReader();
         if (engineAttempt === 1) {
           // Consume first 10 bytes (10%) then fail mid-download.
           await reader.read();
           reader.releaseLock();
           throw new Error('WASM OOM mid-download');
         }
         // Second load: read 12 bytes (12%) and wait while stale load #1 emits
         // chunks to prove load #1 cannot clobber load #2 progress.
         await reader.read();
         await secondEngineReady;
         reader.releaseLock();
         return await EngineFake.create(opts);
       };

       modelLoader = new ModelLoaderService(
           () => {}, (msg: string) => {
             statuses.push(msg);
           }, undefined, flakyCreateEngine, fakeLoadWasm);
       spyOn(console, 'error');
       spyOn(console, 'log');

       // Start load #1 and emit 10 bytes (10%).
       const load1 = modelLoader.loadModelWeights(
           settingsStore.modelSettings, async () => {});
       await new Promise(resolve => setTimeout(resolve, 0));
       firstStreamController.enqueue(new Uint8Array(10));
       await load1;

       // (a) AbortController from load #1 must be aborted on catch.
       expect(firstFetchSignal.aborted).toBeTrue();
       expect(modelLoader.isModelLoading).toBeFalse();
       expect(modelLoader.downloadAbortController).toBeNull();
       expect(modelLoader.downloadProgresses.has(modelKey)).toBeFalse();

       // (b) When the orphaned cache.put rejects after abort, no spurious
       // "Disk quota exceeded" status is emitted.
       rejectFirstCachePut(new DOMException('Aborted', 'AbortError'));
       await new Promise(resolve => setTimeout(resolve, 0));
       expect(statuses.some(s => s.includes('Disk quota exceeded'))).toBeFalse();

       // (c) Stale chunks read by load #1's cacheStream while idle AND while
       // load #2 is running must NOT overwrite load #2's progress.
       firstStreamController.enqueue(new Uint8Array(70));
       await firstCacheReader.read();
       await firstCacheReader.read();
       expect(modelLoader.downloadProgresses.has(modelKey)).toBeFalse();

       // Start load #2 and emit 12 bytes (12%).
       const load2 = modelLoader.loadModelWeights(
           settingsStore.modelSettings, async () => {});
       await new Promise(resolve => setTimeout(resolve, 0));
       secondStreamController.enqueue(new Uint8Array(12));
       await new Promise(resolve => setTimeout(resolve, 0));
       expect(modelLoader.downloadProgresses.get(modelKey)).toBe(12);

       // Load #1 emits another stale chunk (10 more bytes -> would have been
       // 90% on load #1); load #2 must stay cleanly at 12%.
       firstStreamController.enqueue(new Uint8Array(10));
       await firstCacheReader.read();
       expect(modelLoader.downloadProgresses.get(modelKey)).toBe(12);

       resolveSecondEngine();
       secondStreamController.close();
       firstStreamController.close();
       await load2;
       expect(modelLoader.engine).not.toBeNull();
       expect(modelLoader.isModelLoading).toBeFalse();
     });

  describe('with hf:// models', () => {
    const HF_URI = 'hf://litert-community/gemma-4-E2B-it-litert-lm';
    const OLD_URL =
        'https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/0ld/gemma-4-E2B-it-gpu.litertlm';
    const NEW_URL =
        'https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/new/gemma-4-E2B-it-gpu.litertlm';
    let fakeResolve: jasmine.Spy<typeof resolveModel>;
    let mockCache: jasmine.SpyObj<Cache>;

    beforeEach(() => {
      settingsStore.selectedModelPath = HF_URI;
      fakeResolve = jasmine.createSpy('resolveModel').and.callFake(async () => {
        const source = {url: NEW_URL, size: 3};
        return {
          model: source,
          huggingFace: {
            source,
            repo: 'litert-community/gemma-4-E2B-it-litert-lm',
            revision: 'web',
            commit: 'new',
            path: 'gemma-4-E2B-it-gpu.litertlm',
          },
        };
      });
      modelLoader = new ModelLoaderService(
          () => {}, () => {}, undefined, fakeEngineCreate, fakeLoadWasm,
          fakeResolve);
      mockCache = jasmine.createSpyObj<Cache>(
          'Cache', ['match', 'put', 'delete', 'keys']);
      mockCache.match.and.resolveTo(undefined);
      mockCache.put.and.resolveTo();
      mockCache.delete.and.resolveTo(true);
      mockCache.keys.and.resolveTo([]);
      spyOn(window.caches, 'open').and.resolveTo(mockCache);
    });

    function modelResponse(): Response {
      return new Response(new Uint8Array([1, 2, 3]), {
        headers: {'content-length': '3'},
      });
    }

    /** Waits for the downloaded model to be cached. */
    async function flush() {
      await new Promise(resolve => setTimeout(resolve));
    }

    it('downloads and caches the file the model resolves to', async () => {
      spyOn(window, 'fetch').and.resolveTo(modelResponse());

      await modelLoader.loadModelWeights(
          settingsStore.modelSettings, async () => {});
      await flush();

      expect(fakeResolve).toHaveBeenCalledOnceWith(HF_URI);
      expect(window.fetch)
          .toHaveBeenCalledOnceWith(NEW_URL, jasmine.anything());
      expect(mockCache.put)
          .toHaveBeenCalledOnceWith(NEW_URL, jasmine.any(Response));
      expect(modelLoader.engine).not.toBeNull();
    });

    it('reports the cached file under the hf:// URI', async () => {
      spyOn(window, 'fetch').and.resolveTo(modelResponse());
      await modelLoader.loadModelWeights(
          settingsStore.modelSettings, async () => {});
      await flush();
      mockCache.keys.and.resolveTo([new Request(NEW_URL)]);
      mockCache.match.and.callFake(async () => modelResponse());

      await modelLoader.updateCacheSize();

      expect(modelLoader.cachedModels).toEqual(new Map([[HF_URI, 3]]));
    });

    it('loads the cached file without downloading it again', async () => {
      mockCache.match.and.callFake(
          async (request: RequestInfo|URL) =>
              String(request) === NEW_URL ? modelResponse() : undefined);
      spyOn(window, 'fetch');

      await modelLoader.loadModelWeights(
          settingsStore.modelSettings, async () => {});

      expect(window.fetch).not.toHaveBeenCalled();
      expect(modelLoader.engine).not.toBeNull();
    });

    it('replaces the previous file when the repo is updated', async () => {
      window.localStorage.setItem(
          'litertlm-hf-model-urls', JSON.stringify({[HF_URI]: OLD_URL}));
      spyOn(window, 'fetch').and.resolveTo(modelResponse());

      await modelLoader.loadModelWeights(
          settingsStore.modelSettings, async () => {});
      await flush();

      expect(mockCache.put)
          .toHaveBeenCalledOnceWith(NEW_URL, jasmine.any(Response));
      expect(mockCache.delete).toHaveBeenCalledOnceWith(OLD_URL);
    });

    it('loads the last file if the model cannot be looked up', async () => {
      window.localStorage.setItem(
          'litertlm-hf-model-urls', JSON.stringify({[HF_URI]: OLD_URL}));
      fakeResolve.and.rejectWith(new TypeError('Failed to fetch'));
      spyOn(console, 'warn');
      mockCache.match.and.callFake(
          async (request: RequestInfo|URL) =>
              String(request) === OLD_URL ? modelResponse() : undefined);
      spyOn(window, 'fetch');

      await modelLoader.loadModelWeights(
          settingsStore.modelSettings, async () => {});

      expect(window.fetch).not.toHaveBeenCalled();
      expect(modelLoader.engine).not.toBeNull();
    });

    it('fails if the model cannot be looked up and was never loaded',
       async () => {
         fakeResolve.and.rejectWith(new TypeError('Failed to fetch'));
         spyOn(console, 'error');

         await modelLoader.loadModelWeights(
             settingsStore.modelSettings, async () => {});

         expect(modelLoader.engine).toBeNull();
         expect(modelLoader.isModelLoading).toBeFalse();
       });

    it('deletes the cached file of a hf:// model', async () => {
      window.localStorage.setItem(
          'litertlm-hf-model-urls', JSON.stringify({[HF_URI]: NEW_URL}));
      spyOn(window, 'confirm').and.returnValue(true);
      spyOn(modelLoader, 'updateCacheSize').and.resolveTo();

      expect(await modelLoader.deleteModelFromCache(HF_URI)).toBeTrue();
      expect(mockCache.delete).toHaveBeenCalledOnceWith(NEW_URL);
    });

    it('deletes the default models\' old files', async () => {
      const oldDefault =
          'https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it-web.litertlm';
      mockCache.keys.and.resolveTo([new Request(oldDefault)]);

      await modelLoader.updateCacheSize();

      expect(mockCache.delete)
          .toHaveBeenCalledOnceWith(
              jasmine.objectContaining({url: oldDefault}));
      expect(modelLoader.cachedModels.size).toBe(0);
    });

    it('restores built-in hf:// cache mappings when localStorage URL map is missing and prunes superseded revisions',
       async () => {
         // 1. Missing localStorage map: cached built-in resolve URL maps back
         // to its hf:// URI instead of becoming an unmapped orphan.
         window.localStorage.removeItem('litertlm-hf-model-urls');
         mockCache.keys.and.resolveTo([new Request(NEW_URL)]);
         mockCache.match.and.callFake(async () => modelResponse());

         await modelLoader.updateCacheSize();

         expect(modelLoader.cachedModels).toEqual(new Map([[HF_URI, 3]]));
         const restoredHfUrls = JSON.parse(
                                    window.localStorage.getItem(
                                        'litertlm-hf-model-urls') ??
                                    '{}') as Record<string, string>;
         expect(restoredHfUrls[HF_URI]).toBe(NEW_URL);

         // 2. Both OLD_URL and NEW_URL in cache while NEW_URL is active:
         // OLD_URL is pruned unless explicitly pinned as a custom model.
         mockCache.delete.calls.reset();
         mockCache.keys.and.resolveTo(
             [new Request(OLD_URL), new Request(NEW_URL)]);

         await modelLoader.updateCacheSize();

         expect(mockCache.delete)
             .toHaveBeenCalledOnceWith(
                 jasmine.objectContaining({url: OLD_URL}));
         expect(modelLoader.cachedModels).toEqual(new Map([[HF_URI, 3]]));

         // 3. When OLD_URL is explicitly pinned in customModels, keep it.
         mockCache.delete.calls.reset();
         modelLoader.isPinnedCustomUrl = (url: string) => url === OLD_URL;
         mockCache.keys.and.resolveTo(
             [new Request(OLD_URL), new Request(NEW_URL)]);

         await modelLoader.updateCacheSize();

         expect(mockCache.delete).not.toHaveBeenCalled();
         expect(modelLoader.cachedModels).toEqual(new Map([
           [OLD_URL, 3],
           [HF_URI, 3],
         ]));
       });

    it('keeps both revisions and recovers the newest cached revision when localStorage URL map is empty',
       async () => {
         window.localStorage.removeItem('litertlm-hf-model-urls');
         mockCache.keys.and.resolveTo(
             [new Request(OLD_URL), new Request(NEW_URL)]);
         mockCache.match.and.callFake(async () => modelResponse());

         await modelLoader.updateCacheSize();

         expect(mockCache.delete).not.toHaveBeenCalled();
         const restoredHfUrls = JSON.parse(
                                    window.localStorage.getItem(
                                        'litertlm-hf-model-urls') ??
                                    '{}') as Record<string, string>;
         expect(restoredHfUrls[HF_URI]).toBe(NEW_URL);
         expect(modelLoader.cachedModels).toEqual(new Map([[HF_URI, 6]]));
       });

    it('classifies built-in hf:// GPU vs CPU backend slots based on the built-in filename',
       async () => {
         expect(inferBuiltInHfBackendSlot(
                    'gemma-4-E2B-it-gpu.litertlm',
                    'gemma-4-E2B-it-gpu.litertlm'))
             .toBe('gpu');
         expect(inferBuiltInHfBackendSlot(
                    'gemma-4-E2B-it-gpu.litertlm', 'gemma-4-E2B-it.litertlm'))
             .toBe('cpu');
         expect(inferBuiltInHfBackendSlot(
                    'gemma-3-1b-it.litertlm', 'gemma-3-1b-it.litertlm'))
             .toBe('gpu');

         const cpuUrl =
             'https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/new/gemma-4-E2B-it.litertlm';
         window.localStorage.removeItem('litertlm-hf-model-urls');
         mockCache.keys.and.resolveTo([new Request(cpuUrl)]);
         mockCache.match.and.callFake(async () => modelResponse());

         await modelLoader.updateCacheSize();

         const restoredHfUrls = JSON.parse(
                                    window.localStorage.getItem(
                                        'litertlm-hf-model-urls') ??
                                    '{}') as Record<string, string>;
         expect(restoredHfUrls[`${HF_URI}#backend=cpu`]).toBe(cpuUrl);
         expect(restoredHfUrls[HF_URI]).toBeUndefined();
         expect(modelLoader.cachedModels).toEqual(new Map([[HF_URI, 3]]));
       });

    it('still updates hf:// metadata, prunes previousUrl, and refreshes cache size when cache.put resolves after engine failure',
       async () => {
         window.localStorage.setItem(
             'litertlm-hf-model-urls', JSON.stringify({[HF_URI]: OLD_URL}));

         let fetchSignal!: AbortSignal;
         spyOn(window, 'fetch')
             .and.callFake(
                 async (_input: RequestInfo|URL, init?: RequestInit) => {
                   fetchSignal = init!.signal!;
                   return modelResponse();
                 });

         let resolveCachePut!: () => void;
         mockCache.put.and.callFake(
             () => new Promise<void>(resolve => {
               resolveCachePut = resolve;
             }));

         const failingCreateEngine: typeof Engine.create = async (opts) => {
           const reader = (opts.model as ReadableStream<Uint8Array>).getReader();
           while (!(await reader.read()).done) {
             // Drain body to simulate streaming finishing before compile fails.
           }
           reader.releaseLock();
           throw new Error('GPU shader compilation failed');
         };
         modelLoader = new ModelLoaderService(
             () => {}, () => {}, undefined, failingCreateEngine, fakeLoadWasm,
             fakeResolve);
         const updateCacheSizeSpy =
             spyOn(modelLoader, 'updateCacheSize').and.resolveTo();
         spyOn(console, 'error');

         await modelLoader.loadModelWeights(
             settingsStore.modelSettings, async () => {});

         expect(fetchSignal.aborted).toBeTrue();
         expect(modelLoader.engine).toBeNull();

         // cache.put completes after loadModelWeights aborted its controller:
         // the new weights are on disk, so URL map, old-file cleanup, and cache
         // size refresh must still run.
         resolveCachePut();
         await flush();

         const storedHfUrls = JSON.parse(
                                  window.localStorage.getItem(
                                      'litertlm-hf-model-urls') ??
                                  '{}') as Record<string, string>;
         expect(storedHfUrls[HF_URI]).toBe(NEW_URL);
         expect(mockCache.delete).toHaveBeenCalledOnceWith(OLD_URL);
         expect(updateCacheSizeSpy).toHaveBeenCalledTimes(1);
       });
  });

  it('encodes special characters in uploaded filenames and infers display metadata from cache keys',
     async () => {
       const mockCache = {
         put: jasmine.createSpy().and.resolveTo(undefined),
       };
       spyOn(window.caches, 'open').and.resolveTo(mockCache as unknown as Cache);
       spyOn(modelLoader, 'updateCacheSize').and.resolveTo();

       const file = new File(
           ['weights'], 'my model #1?.litertlm',
           {type: 'application/octet-stream'});
       const imported = await modelLoader.importCustomModel(file);

       expect(imported.path)
           .toBe('https://local-model/my%20model%20%231%3F.litertlm');
       expect(imported.filename).toBe('my model #1?.litertlm');
       expect(imported.name).toBe('my model #1?');
       expect(mockCache.put)
           .toHaveBeenCalledOnceWith(imported.path, jasmine.any(Response));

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

  it('imports custom model correctly', async () => {
    const mockCache = {
      put: jasmine.createSpy().and.resolveTo(true)
    };
    spyOn(window.caches, 'open').and.resolveTo(mockCache as unknown as Cache);
    spyOn(modelLoader, 'updateCacheSize').and.resolveTo();

    const file = new File(['model data'], 'custom-model.litertlm', {type: 'application/octet-stream'});
    const customModel = await modelLoader.importCustomModel(file);

    expect(customModel.path).toBe('https://local-model/custom-model.litertlm');
    expect(customModel.name).toBe('custom-model');
    expect(customModel.filename).toBe('custom-model.litertlm');
    expect(customModel.size).toBe('10 B');
    expect(window.caches.open).toHaveBeenCalledWith('litertlm-models');
    expect(mockCache.put).toHaveBeenCalled();
    expect(modelLoader.updateCacheSize).toHaveBeenCalled();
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
  });

  it('keys models by their normalized URL', () => {
    expect(getModelKey('https://local-model/my model.litertlm'))
        .toBe('https://local-model/my%20model.litertlm');
    expect(getModelKey('local-dir://dir/model.litertlm'))
        .toBe('local-dir://dir/model.litertlm');
    expect(getModelKey('not a url')).toBe('not a url');
  });

  it('loadModelWeights fails if local model is not in cache', async () => {
    settingsStore.selectedModelPath = 'https://local-model/missing-model.litertlm';

    const mockCache = {
      match: jasmine.createSpy().and.resolveTo(undefined)
    };
    spyOn(window.caches, 'open').and.resolveTo(mockCache as unknown as Cache);
    spyOn(window, 'fetch');

    const onModelLoaded = jasmine.createSpy('onModelLoaded').and.resolveTo();

    await modelLoader.loadModelWeights(settingsStore.modelSettings, onModelLoaded);

    expect(window.caches.open).toHaveBeenCalledWith('litertlm-models');
    expect(mockCache.match).toHaveBeenCalledWith('https://local-model/missing-model.litertlm');
    expect(window.fetch).not.toHaveBeenCalled();
    expect(modelLoader.engine).toBeNull();
    expect(onModelLoaded).not.toHaveBeenCalled();
    expect(modelLoader.isModelLoading).toBeFalse();
  });



  it('loadModelWeights loads from local directory', async () => {
    settingsStore.selectedModelPath = 'local-dir://gemma.litertlm';

    const mockFile = new File(['model data'], 'gemma.litertlm', {type: 'application/octet-stream'});
    const mockLocalDirService = jasmine.createSpyObj('LocalDirectoryService', ['getFile']);
    mockLocalDirService.getFile.and.resolveTo(mockFile);

    modelLoader = new ModelLoaderService(
        () => {}, (msg: string) => {}, mockLocalDirService,
        fakeEngineCreate, fakeLoadWasm);

    const onModelLoaded = jasmine.createSpy('onModelLoaded').and.resolveTo();

    await modelLoader.loadModelWeights(settingsStore.modelSettings, onModelLoaded);

    expect(mockLocalDirService.getFile).toHaveBeenCalledWith('local-dir://gemma.litertlm');
    expect(modelLoader.engine).toBeDefined();
    expect(onModelLoaded).toHaveBeenCalled();
    expect(modelLoader.isModelLoading).toBeFalse();
  });

  describe('needsModelReload', () => {
    it('returns true when engine is null', () => {
      modelLoader.engine = null;
      expect(modelLoader.needsModelReload(settingsStore.modelSettings)).toBeTrue();
    });

    it('returns false after successful load', async () => {
      const mockStream = new ReadableStream({
        start(controller) {
          controller.enqueue(new Uint8Array([1, 2, 3]));
          controller.close();
        }
      });
      const mockCache = {
        match: jasmine.createSpy().and.resolveTo({
          headers: new Headers({'content-length': '3'}),
          body: mockStream,
        })
      };
      spyOn(window.caches, 'open').and.resolveTo(mockCache as unknown as Cache);

      settingsStore.selectedModelPath = 'https://example.com/model.litertlm';
      settingsStore.contextLength = 2048;
      settingsStore.topK = 32;

      await modelLoader.loadModelWeights(settingsStore.modelSettings, async () => {});

      expect(modelLoader.needsModelReload(settingsStore.modelSettings)).toBeFalse();
    });

    it('returns true when selectedModelPath changes', async () => {
      const mockStream = new ReadableStream({
        start(controller) {
          controller.enqueue(new Uint8Array([1, 2, 3]));
          controller.close();
        }
      });
      const mockCache = {
        match: jasmine.createSpy().and.resolveTo({
          headers: new Headers({'content-length': '3'}),
          body: mockStream,
        })
      };
      spyOn(window.caches, 'open').and.resolveTo(mockCache as unknown as Cache);

      settingsStore.selectedModelPath = 'https://example.com/model.litertlm';
      await modelLoader.loadModelWeights(settingsStore.modelSettings, async () => {});

      expect(modelLoader.needsModelReload(settingsStore.modelSettings)).toBeFalse();

      settingsStore.selectedModelPath = 'https://example.com/different.litertlm';
      expect(modelLoader.needsModelReload(settingsStore.modelSettings)).toBeTrue();
    });

    it('returns true when contextLength changes', async () => {
      const mockStream = new ReadableStream({
        start(controller) {
          controller.enqueue(new Uint8Array([1, 2, 3]));
          controller.close();
        }
      });
      const mockCache = {
        match: jasmine.createSpy().and.resolveTo({
          headers: new Headers({'content-length': '3'}),
          body: mockStream,
        })
      };
      spyOn(window.caches, 'open').and.resolveTo(mockCache as unknown as Cache);

      settingsStore.selectedModelPath = 'https://example.com/model.litertlm';
      settingsStore.contextLength = 2048;
      await modelLoader.loadModelWeights(settingsStore.modelSettings, async () => {});

      expect(modelLoader.needsModelReload(settingsStore.modelSettings)).toBeFalse();

      settingsStore.contextLength = 4096;
      expect(modelLoader.needsModelReload(settingsStore.modelSettings)).toBeTrue();
    });

    it('returns true when topK changes under non-greedy sampler', async () => {
      const mockStream = new ReadableStream({
        start(controller) {
          controller.enqueue(new Uint8Array([1, 2, 3]));
          controller.close();
        }
      });
      const mockCache = {
        match: jasmine.createSpy().and.resolveTo({
          headers: new Headers({'content-length': '3'}),
          body: mockStream,
        })
      };
      spyOn(window.caches, 'open').and.resolveTo(mockCache as unknown as Cache);

      settingsStore.selectedModelPath = 'https://example.com/model.litertlm';
      settingsStore.samplerType = 'top_k';
      settingsStore.topK = 32;
      await modelLoader.loadModelWeights(settingsStore.modelSettings, async () => {});

      expect(modelLoader.needsModelReload(settingsStore.modelSettings)).toBeFalse();

      settingsStore.topK = 64;
      expect(modelLoader.needsModelReload(settingsStore.modelSettings)).toBeTrue();
    });

    it('returns false when topK changes under greedy sampler', async () => {
      const mockStream = new ReadableStream({
        start(controller) {
          controller.enqueue(new Uint8Array([1, 2, 3]));
          controller.close();
        }
      });
      const mockCache = {
        match: jasmine.createSpy().and.resolveTo({
          headers: new Headers({'content-length': '3'}),
          body: mockStream,
        })
      };
      spyOn(window.caches, 'open').and.resolveTo(mockCache as unknown as Cache);

      settingsStore.selectedModelPath = 'https://example.com/model.litertlm';
      settingsStore.samplerType = 'greedy';
      settingsStore.topK = 32;
      await modelLoader.loadModelWeights(settingsStore.modelSettings, async () => {});

      settingsStore.topK = 64;
      expect(modelLoader.needsModelReload(settingsStore.modelSettings)).toBeFalse();
    });

    it('returns true when switching from greedy to non-greedy with topK differing from default max_top_k',
       async () => {
         const createEngine = jasmine.createSpy('createEngine')
                                  .and.callFake(
                                      async (settings, hint) =>
                                          await EngineFake.create(
                                              settings, hint));
         modelLoader = new ModelLoaderService(
             () => {}, () => {}, undefined, createEngine, fakeLoadWasm);
         spyOn(window.caches, 'open').and.callFake(async () => fakeCache());

         settingsStore.selectedModelPath = 'https://example.com/model.litertlm';
         settingsStore.samplerType = 'greedy';
         settingsStore.topK = 96;
         await modelLoader.loadModelWeights(
             settingsStore.modelSettings, async () => {});

         expect((createEngine.calls.mostRecent()
                     .args[0]
                     .mainExecutorSettings?.backendConfig as GpuArtisanConfig)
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
         expect((createEngine.calls.mostRecent()
                     .args[0]
                     .mainExecutorSettings?.backendConfig as GpuArtisanConfig)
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
          () => {}, () => {}, undefined, createEngine, fakeLoadWasm);
      settingsStore.selectedModelPath = 'https://example.com/model.litertlm';
    });

    async function load() {
      if (jasmine.isSpy(window.caches.open)) {
        (window.caches.open as jasmine.Spy).and.resolveTo(fakeCache());
      } else {
        spyOn(window.caches, 'open').and.resolveTo(fakeCache());
      }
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
         expect(callArgs.mainExecutorSettings?.maxNumImages).toBeUndefined();
         expect(callArgs.mainExecutorSettings?.backendConfig).toBeUndefined();

         // -gpu.litertlm models coerce textBackend back to GPU (backend omitted).
         settingsStore.selectedModelPath =
             'https://example.com/gemma-4-E2B-it-gpu.litertlm';
         await load();
         callArgs = createEngine.calls.mostRecent().args[0];
         expect(callArgs.backend).toBeUndefined();
         expect(callArgs.mainExecutorSettings?.maxNumImages).toBe(8);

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
         expect(callArgs.mainExecutorSettings?.maxNumImages).toBe(0);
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
         expect((callArgs.mainExecutorSettings?.backendConfig as
                 GpuArtisanConfig | undefined)
                    ?.use_autosized_ringbuffers)
             .toBeTrue();
         settingsStore.useAutosizedRingbuffers = false;
         expect(modelLoader.needsModelReload(settingsStore.modelSettings))
             .toBeTrue();
         await load();
         callArgs = createEngine.calls.mostRecent().args[0];
         expect(callArgs.mainExecutorSettings?.backendConfig).toEqual({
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
});
