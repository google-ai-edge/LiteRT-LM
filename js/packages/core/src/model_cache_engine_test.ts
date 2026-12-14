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

import {Backend, Engine, LiteRtLm, loadLiteRtLm, ModelLoadProgress, unloadLiteRtLm} from '@litert-lm/core';
import {createCacheApiModelCache, getDefaultModelCache, ModelCache} from '@litert-lm/core/model_cache';
// Placeholder for internal dependency on trusted resource url

const MODEL_PATH = '/models/tiny_gemma.litertlm';
/**
 * Timeout for tests that store the model, since its 320 MB are hashed (at
 * about 120 MiB/s) while they're stored.
 */
const CACHING_TIMEOUT_MS = 60_000;

/** Returns whether `path` is served, e.g. not by the open-source runner. */
async function isServed(path: string): Promise<boolean> {
  try {
    const response = await fetch(path, {method: 'HEAD'});
    return response.ok;
  } catch {
    return false;
  }
}

// Loads real engines with the browser's Cache API, Storage Buckets and Web
// Locks.
describe('Engine model caching', () => {
  const cacheName = `litertlm-models-test-${Date.now()}`;
  let liteRtLm: LiteRtLm;
  let cache: ModelCache;
  // The open-source unit test runner doesn't serve `/models`.
  let modelAvailable = false;

  beforeAll(async () => {
    unloadLiteRtLm();
    liteRtLm = await loadLiteRtLm('/wasm');
    modelAvailable = await isServed(MODEL_PATH);
  });

  /** Marks the current spec pending unless the model is served. */
  function skipUnlessModelAvailable() {
    if (!modelAvailable) {
      pending(`${MODEL_PATH} is not served.`);
    }
  }

  beforeEach(() => {
    cache = createCacheApiModelCache({cacheName, persistentStorage: false});
  });

  afterEach(async () => {
    for (const model of await cache.list!()) {
      await cache.delete!(model.key);
    }
  });

  async function createEngine(onProgress?: (p: ModelLoadProgress) => void):
      Promise<Engine> {
    return Engine.create({
      model: MODEL_PATH,
      backend: Backend.CPU,
      maxNumTokens: 128,
      modelCache: cache,
      onModelLoadProgress: onProgress,
    });
  }

  it('caches by default in Chrome', () => {
    expect(liteRtLm).toBeDefined();
    expect(getDefaultModelCache()).toBeDefined();
  });

  it('loads a model from the cache the second time', async () => {
    skipUnlessModelAvailable();
    const firstSources = new Set<string>();
    const first = await createEngine(p => {
      firstSources.add(p.source);
    });
    // Creating the engine waits for the model to be stored.
    const cached = await cache.get({url: MODEL_PATH});
    expect(cached).toBeDefined();
    await first.close();
    expect(firstSources).toEqual(new Set(['network']));

    let lastProgress: ModelLoadProgress|undefined;
    const second = await createEngine(p => {
      lastProgress = p;
    });
    await second.close();

    expect(lastProgress).toEqual(jasmine.objectContaining({
      source: 'cache',
      cacheName,
      totalBytes: cached!.size,
    }));
    expect(lastProgress!.loadedBytes).toBeGreaterThan(0);
    const [info] = await cache.list!();
    expect(info).toEqual(jasmine.objectContaining({
      key: new URL(MODEL_PATH, location.href).href,
      size: cached!.size,
    }));
  }, CACHING_TIMEOUT_MS);

  it('does not cache with modelCache: false', async () => {
    skipUnlessModelAvailable();
    const engine = await Engine.create({
      model: MODEL_PATH,
      backend: Backend.CPU,
      maxNumTokens: 128,
      modelCache: false,
    });
    await engine.close();

    expect(await cache.get({url: MODEL_PATH})).toBeUndefined();
  }, CACHING_TIMEOUT_MS);
});
