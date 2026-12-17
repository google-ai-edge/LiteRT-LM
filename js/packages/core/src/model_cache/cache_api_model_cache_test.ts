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

import {createCacheApiModelCache, getDefaultModelCache, importModel, QUOTA_MARGIN_BYTES, resetModelCacheStateForTesting} from './cache_api_model_cache.js';
import {setCacheEnvironmentForTesting} from './environment.js';
import {getCacheLockName, getModelLockName, getSectionLockName} from './locks.js';
import {type LitertlmSection} from './model_cache_wasm.js';
import {readModelLayout} from './model_layout.js';
import {createUnkeyedSectionUrl, getManifestUrl, getSectionUrl, isSectionUrl, type ModelManifest} from './model_manifest.js';
import {buildTestLitertlm, ControlledSource, FakeCache, FakeCacheStorage, FakeLockManager, FakeStorageBucketManager, FakeStorageManager, flush, streamOf} from './testing/fakes.js';

const FIXTURE_URL = '/testdata/test_embedding_external_weights.litertlm';
const MODEL_URL = 'https://example.com/model.litertlm';
const OTHER_URL = 'https://example.com/other.litertlm';
const CHUNK_SIZE = 64 * 1024;
const FUTURE_MANIFEST = JSON.stringify({
  format: 'litertlm-model-manifest',
  version: 2,
});

async function subtleSha256(data: Uint8Array<ArrayBuffer>): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', data);
  return Array.from(new Uint8Array(digest), (b) =>
    b.toString(16).padStart(2, '0'),
  ).join('');
}

/** Returns the sections of a `.litertlm` file. */
async function getSections(model: Uint8Array): Promise<LitertlmSection[]> {
  return (await readModelLayout(async (size) => model.subarray(0, size)))
    .sections;
}

/** Returns the total size of `sections`. */
function totalSize(sections: LitertlmSection[]): number {
  return sections.reduce((sum, s) => sum + s.endOffset - s.beginOffset, 0);
}

/**
 * Returns a copy of `model` with each section's SHA-256 in the header replaced
 * by `replace(sha256)`, which must have the same length.
 */
async function withHeaderHashes(
  model: Uint8Array,
  replace: (sha256: string) => string,
): Promise<Uint8Array<ArrayBuffer>> {
  const sections = await getSections(model);
  const copy = model.slice();
  const header = copy.subarray(0, sections[0].beginOffset);
  for (const {sha256} of sections) {
    if (!sha256) continue;
    const from = new TextEncoder().encode(sha256);
    const to = new TextEncoder().encode(replace(sha256));
    for (let i = 0; i + from.length <= header.length; i++) {
      if (from.every((byte, j) => header[i + j] === byte)) {
        header.set(to, i);
      }
    }
  }
  return copy;
}

describe('createCacheApiModelCache', () => {
  /** A model whose header gives some or all of its sections' SHA-256s. */
  let model: Uint8Array<ArrayBuffer>;
  let sections: LitertlmSection[];
  let hashedSections: LitertlmSection[];
  /** The same model, without SHA-256s in its header. */
  let legacyModel: Uint8Array<ArrayBuffer>;
  let caches: FakeCacheStorage;
  let storage: FakeStorageManager;
  let locks: FakeLockManager;

  beforeAll(async () => {
    const response = await fetch(FIXTURE_URL);
    expect(response.ok).toBeTrue();
    model = new Uint8Array(await response.arrayBuffer());
    sections = await getSections(model);
    hashedSections = sections.filter((section) => section.sha256);
    expect(sections.length).toBeGreaterThan(1);
    expect(hashedSections.length).toBeGreaterThan(0);
    legacyModel = await withHeaderHashes(model, () => '0'.repeat(64));
    expect((await getSections(legacyModel)).some((s) => s.sha256)).toBeFalse();
  });

  beforeEach(() => {
    resetModelCacheStateForTesting();
    caches = new FakeCacheStorage();
    storage = new FakeStorageManager();
    locks = new FakeLockManager();
    setCacheEnvironmentForTesting({
      caches,
      storage,
      locks,
      storageBuckets: undefined,
      baseUrl: 'https://example.com/app/',
    });
  });

  afterEach(() => {
    setCacheEnvironmentForTesting();
    resetModelCacheStateForTesting();
  });

  async function defaultCache(): Promise<FakeCache> {
    return caches.open('litertlm-models');
  }

  async function readBlob(blob: Blob | undefined): Promise<Uint8Array> {
    expect(blob).toBeDefined();
    return new Uint8Array(await blob!.arrayBuffer());
  }

  async function sectionUrls(): Promise<string[]> {
    return [...(await defaultCache()).entries.keys()].filter(isSectionUrl);
  }

  async function manifestSize(key: string): Promise<number> {
    return (await defaultCache()).entries.get(getManifestUrl(key))!.body
      .length;
  }

  async function readManifest(key: string): Promise<ModelManifest> {
    const entry = (await defaultCache()).entries.get(getManifestUrl(key));
    expect(entry).toBeDefined();
    return JSON.parse(new TextDecoder().decode(entry!.body)) as ModelManifest;
  }

  it('returns undefined for a model that is not cached', async () => {
    const cache = createCacheApiModelCache();
    expect(await cache.get({url: MODEL_URL})).toBeUndefined();
  });

  it('rejects when the Cache API is unavailable and retries opening next time', async () => {
    setCacheEnvironmentForTesting({
      caches: undefined,
      storage,
      locks,
      storageBuckets: undefined,
      baseUrl: 'https://example.com/app/',
    });
    const cache = createCacheApiModelCache();

    await expectAsync(cache.get({url: MODEL_URL})).toBeRejectedWithError(
      /Cache API is not available/,
    );

    setCacheEnvironmentForTesting({
      caches,
      storage,
      locks,
      storageBuckets: undefined,
      baseUrl: 'https://example.com/app/',
    });
    expect(await cache.get({url: MODEL_URL})).toBeUndefined();
  });

  it('stores a model section by section and reads it back', async () => {
    const cache = createCacheApiModelCache();

    await cache.put(
      {url: MODEL_URL, size: model.length},
      streamOf(model, CHUNK_SIZE),
    );

    expect(await readBlob(await cache.get({url: MODEL_URL}))).toEqual(model);
    const urls = await sectionUrls();
    expect(urls.length).toBe(sections.length);
    for (const {sha256} of hashedSections) {
      expect(urls).toContain(getSectionUrl(sha256));
    }
    const manifest = await readManifest(MODEL_URL);
    expect(manifest.size).toBe(model.length);
    expect(manifest.url).toBe(MODEL_URL);
    for (const section of manifest.sections) {
      expect(section.sha256).toBe(
        await subtleSha256(model.slice(section.begin, section.end)),
      );
    }
  });

  it('stores a model whose header has no hashes', async () => {
    const cache = createCacheApiModelCache();

    await cache.put({url: MODEL_URL}, streamOf(legacyModel, CHUNK_SIZE));

    expect(await readBlob(await cache.get({url: MODEL_URL}))).toEqual(
      legacyModel,
    );
    const manifest = await readManifest(MODEL_URL);
    expect(manifest.size).toBe(legacyModel.length);
    for (const section of manifest.sections) {
      expect(section.embeddedSha256).toBeFalse();
      expect(section.url).not.toBe(getSectionUrl(section.sha256));
      expect(section.sha256).toBe(
        await subtleSha256(legacyModel.slice(section.begin, section.end)),
      );
    }
    expect((await sectionUrls()).length).toBe(sections.length);
  });

  it('stores a Blob', async () => {
    const cache = createCacheApiModelCache();

    await cache.put({url: MODEL_URL}, new Blob([model]));

    expect(await readBlob(await cache.get({url: MODEL_URL}))).toEqual(model);
  });

  it('stores the Hugging Face repo, revision, and path', async () => {
    const cache = createCacheApiModelCache();
    const url =
      'https://huggingface.co/org/repo/resolve/c0ffee/dir/model%20v2.litertlm';

    await cache.put({url, sha256: 'ab'.repeat(32)}, new Blob([model]));

    expect(await cache.list()).toEqual([
      {
        key: 'ab'.repeat(32),
        url,
        sha256: 'ab'.repeat(32),
        size: model.length,
        storedAt: jasmine.any(Date),
        hfRepo: 'org/repo',
        hfRevision: 'c0ffee',
        hfPath: 'dir/model v2.litertlm',
      },
    ]);
  });

  it('never stores the access token', async () => {
    const cache = createCacheApiModelCache();

    await cache.put(
      {url: MODEL_URL, accessToken: 'secret'},
      new Blob([model]),
    );

    for (const entry of (await defaultCache()).entries.values()) {
      for (const [, value] of entry.headers) {
        expect(value).not.toContain('secret');
      }
    }
    expect(JSON.stringify(await readManifest(MODEL_URL))).not.toContain(
      'secret',
    );
  });

  it('shares sections between models', async () => {
    const cache = createCacheApiModelCache();
    await cache.put({url: MODEL_URL}, new Blob([model]));
    const entries = await defaultCache();
    const bytesRead = entries.bytesRead;

    await cache.put({url: OTHER_URL}, new Blob([model]));

    expect((await sectionUrls()).length).toBe(sections.length);
    // Only the hashed sections are known to be cached before they're
    // downloaded. The rest are written, then found to be duplicates.
    expect(entries.bytesRead - bytesRead).toBe(
      totalSize(sections) -
        totalSize(hashedSections) +
        (await manifestSize(OTHER_URL)),
    );
    expect(await readBlob(await cache.get({url: OTHER_URL}))).toEqual(model);
  });

  it('keeps one copy of identical sections without hashes', async () => {
    const cache = createCacheApiModelCache();
    await cache.put({url: MODEL_URL}, new Blob([legacyModel]));
    const urls = await sectionUrls();

    await cache.put({url: OTHER_URL}, new Blob([legacyModel]));

    expect(await sectionUrls()).toEqual(urls);
    expect((await readManifest(OTHER_URL)).sections.map((s) => s.url)).toEqual(
      (await readManifest(MODEL_URL)).sections.map((s) => s.url),
    );
    expect(await readBlob(await cache.get({url: OTHER_URL}))).toEqual(
      legacyModel,
    );
  });

  it('reuses sections stored without hashes for one with hashes', async () => {
    const cache = createCacheApiModelCache();
    await cache.put({url: MODEL_URL}, new Blob([legacyModel]));
    const entries = await defaultCache();
    const bytesRead = entries.bytesRead;
    const urls = await sectionUrls();

    await cache.put({url: OTHER_URL}, streamOf(model, CHUNK_SIZE));

    // The hashed sections weren't written again.
    expect(entries.bytesRead - bytesRead).toBe(
      totalSize(sections) -
        totalSize(hashedSections) +
        (await manifestSize(OTHER_URL)),
    );
    expect(await sectionUrls()).toEqual(urls);
    expect(await readBlob(await cache.get({url: OTHER_URL}))).toEqual(model);
  });

  it('prefers sections stored by hash to equal ones without', async () => {
    const cache = createCacheApiModelCache();
    await cache.put({url: MODEL_URL}, new Blob([model]));

    await cache.put({url: OTHER_URL}, new Blob([legacyModel]));

    const manifest = await readManifest(OTHER_URL);
    for (const {index, sha256} of hashedSections) {
      expect(manifest.sections.find((s) => s.index === index)!.url).toBe(
        getSectionUrl(sha256),
      );
    }
    expect((await sectionUrls()).length).toBe(sections.length);
  });

  it('locks the cache shared and new hashed sections exclusively', async () => {
    const cache = createCacheApiModelCache();

    await cache.put({url: MODEL_URL}, new Blob([model]));

    expect(locks.requests).toEqual([
      {name: getCacheLockName('litertlm-models'), mode: 'shared'},
      ...hashedSections.map((s) => ({
        name: getSectionLockName(s.sha256),
        mode: 'exclusive' as LockMode,
      })),
    ]);
  });

  it('reuses a hashed section written earlier in the same model without relocking', async () => {
    const cache = createCacheApiModelCache();
    const bytes = new Uint8Array([1, 2, 3, 4]);
    const sha256 = await subtleSha256(bytes);
    const duplicate = buildTestLitertlm([
      {begin: 512, end: 516, data: bytes, sha256},
      {begin: 520, end: 524, data: bytes, sha256},
    ]);

    await cache.put({url: MODEL_URL}, new Blob([duplicate]));

    expect(
      locks.requests.filter((r) => r.name === getSectionLockName(sha256)),
    ).toEqual([{name: getSectionLockName(sha256), mode: 'exclusive'}]);
    expect(await readBlob(await cache.get({url: MODEL_URL}))).toEqual(
      duplicate,
    );
  });

  it('reuses an unhashed section written earlier in the same model', async () => {
    const cache = createCacheApiModelCache();
    const bytes = new Uint8Array([1, 2, 3, 4]);
    const duplicate = buildTestLitertlm([
      {begin: 512, end: 516, data: bytes},
      {begin: 520, end: 524, data: bytes},
    ]);

    await cache.put({url: MODEL_URL}, new Blob([duplicate]));

    expect((await sectionUrls()).length).toBe(1);
    expect(await readBlob(await cache.get({url: MODEL_URL}))).toEqual(
      duplicate,
    );
  });

  it("stores nothing if a section doesn't match its hash", async () => {
    const cache = createCacheApiModelCache();
    const bad = hashedSections[0].sha256;
    const wrong = `${bad.slice(0, 63)}${bad[63] === '0' ? '1' : '0'}`;
    const corrupted = await withHeaderHashes(model, (sha256) =>
      sha256 === bad ? wrong : sha256,
    );

    await expectAsync(
      cache.put({url: MODEL_URL}, new Blob([corrupted])),
    ).toBeRejectedWithError(/SHA-256 is .*, but the model's header says/);

    expect(await cache.get({url: MODEL_URL})).toBeUndefined();
    expect(await sectionUrls()).not.toContain(getSectionUrl(wrong));
  });

  it('rejects a model with data between its sections', async () => {
    const cache = createCacheApiModelCache();
    let position = sections[0].beginOffset;
    let padding = -1;
    for (const section of sections) {
      if (section.beginOffset > position) {
        padding = position;
        break;
      }
      position = section.endOffset;
    }
    if (padding < 0 && position < model.length) padding = position;
    if (padding < 0) {
      pending('The test model has no padding.');
      return;
    }
    const corrupted = model.slice();
    corrupted[padding] = 1;

    await expectAsync(
      cache.put({url: MODEL_URL}, new Blob([corrupted])),
    ).toBeRejectedWithError(/data outside its sections/);
    expect(await cache.get({url: MODEL_URL})).toBeUndefined();
  });

  it('stores nothing if the stream is shorter than the size', async () => {
    const cache = createCacheApiModelCache();

    await expectAsync(
      cache.put(
        {url: MODEL_URL, size: model.length + 1},
        streamOf(model, CHUNK_SIZE),
      ),
    ).toBeRejected();

    expect(await cache.get({url: MODEL_URL})).toBeUndefined();
  });

  it('stores nothing if the write is aborted', async () => {
    const cache = createCacheApiModelCache();
    const source = new ControlledSource();
    const controller = new AbortController();

    const put = cache.put({url: MODEL_URL}, source.stream, {
      signal: controller.signal,
    });
    source.enqueue(model.slice(0, sections[0].endOffset + 10));
    await flush();
    controller.abort(new Error('stop'));

    await expectAsync(put).toBeRejectedWithError('stop');
    expect(await cache.get({url: MODEL_URL})).toBeUndefined();
    expect(source.cancelled).toBeTrue();
  });

  it('does not store the manifest if aborted right before writing it', async () => {
    const cache = createCacheApiModelCache();
    const entries = await defaultCache();
    const controller = new AbortController();
    const manifestUrl = getManifestUrl(MODEL_URL);
    const originalMatch = entries.match.bind(entries);
    spyOn(entries, 'match').and.callFake(async (request: string) => {
      const result = await originalMatch(request);
      if (request === manifestUrl) {
        controller.abort(new Error('late abort'));
      }
      return result;
    });

    await expectAsync(
      cache.put({url: MODEL_URL}, new Blob([model]), {
        signal: controller.signal,
      }),
    ).toBeRejectedWithError('late abort');
    expect(entries.entries.has(manifestUrl)).toBeFalse();
  });

  it('removes the sections without hashes if the stream fails', async () => {
    const cache = createCacheApiModelCache();
    const source = new ControlledSource();

    const put = cache.put({url: MODEL_URL}, source.stream);
    source.enqueue(legacyModel.slice(0, sections[1].endOffset + 10));
    await flush();
    await flush();
    source.error(new Error('network error'));

    await expectAsync(put).toBeRejectedWithError('network error');
    expect(await sectionUrls()).toEqual([]);
    expect(await cache.get({url: MODEL_URL})).toBeUndefined();
  });

  it('keeps hashed sections stored before the stream failed', async () => {
    const cache = createCacheApiModelCache();
    const first = sections[0];
    if (!first.sha256) {
      pending("The test model's first section has no hash.");
      return;
    }

    await expectAsync(
      cache.put(
        {url: MODEL_URL, size: model.length},
        streamOf(model.slice(0, first.endOffset + 1), CHUNK_SIZE),
      ),
    ).toBeRejected();

    expect(await sectionUrls()).toEqual([getSectionUrl(first.sha256)]);
    const found = await cache.getSections!([first.sha256]);
    expect(found.get(first.sha256)?.size).toBe(
      first.endOffset - first.beginOffset,
    );
  });

  it('skips the write if there is not enough quota', async () => {
    storage.quota = QUOTA_MARGIN_BYTES + sections[0].beginOffset;
    storage.usage = 0;
    const cache = createCacheApiModelCache();
    const source = new ControlledSource();
    const put = cache.put({url: MODEL_URL}, source.stream);
    source.enqueue(model.slice(0, sections[0].beginOffset));

    await expectAsync(put).toBeRejectedWith(
      jasmine.objectContaining({name: 'QuotaExceededError'}),
    );

    expect(source.cancelled).toBeTrue();
    expect((await defaultCache()).entries.size).toBe(0);
    expect(storage.persistCalls).toBe(0);
  });

  it('only needs quota for the sections that are not cached', async () => {
    const cache = createCacheApiModelCache();
    await cache.put({url: MODEL_URL}, new Blob([model]));
    storage.quota =
      QUOTA_MARGIN_BYTES + model.length - totalSize(hashedSections);
    storage.usage = 0;

    await cache.put({url: OTHER_URL}, new Blob([model]));

    expect(await cache.get({url: OTHER_URL})).toBeDefined();
  });

  it('treats a model of the wrong size as a miss', async () => {
    const cache = createCacheApiModelCache();
    await cache.put({url: MODEL_URL}, new Blob([model]));

    expect(
      await cache.get({url: MODEL_URL, size: model.length + 1}),
    ).toBeUndefined();
    expect(await cache.get({url: MODEL_URL, size: model.length})).toBeDefined();
  });

  it('validates source.sha256 and normalizes it to lowercase', async () => {
    const cache = createCacheApiModelCache();
    const shaA = 'ab'.repeat(32);
    const shaB = 'cd'.repeat(32);

    await cache.put(
      {url: MODEL_URL, cacheKey: 'shared-key', sha256: shaA.toUpperCase()},
      new Blob([model]),
    );

    expect((await readManifest('shared-key')).sha256).toBe(shaA);
    expect(
      await cache.get({
        url: MODEL_URL,
        cacheKey: 'shared-key',
        sha256: shaA.toUpperCase(),
      }),
    ).toBeDefined();
    expect(
      await cache.get({
        url: MODEL_URL,
        cacheKey: 'shared-key',
        sha256: shaB,
      }),
    ).toBeUndefined();

    // A manifest stored without a sha256 is a miss when sha256 is requested.
    await cache.put({url: OTHER_URL, cacheKey: 'no-sha'}, new Blob([model]));
    expect(
      await cache.get({url: OTHER_URL, cacheKey: 'no-sha', sha256: shaA}),
    ).toBeUndefined();
  });

  it('treats a model with a missing section as a miss', async () => {
    const cache = createCacheApiModelCache();
    await cache.put({url: MODEL_URL}, new Blob([model]));
    const [url] = await sectionUrls();

    await (await defaultCache()).delete(url);

    expect(await cache.get({url: MODEL_URL})).toBeUndefined();
  });

  it('recovers when a cached hashed or unkeyed section is truncated', async () => {
    const cache = createCacheApiModelCache();
    const entries = await defaultCache();

    // Hashed section truncation recovered by hashed put.
    await cache.put({url: MODEL_URL}, new Blob([model]));
    const hashedUrl = getSectionUrl(hashedSections[0].sha256);
    entries.entries.set(hashedUrl, {
      body: new Uint8Array([1, 2]),
      headers: new Headers(),
    });
    expect(await cache.get({url: MODEL_URL})).toBeUndefined();
    await cache.put({url: MODEL_URL}, new Blob([model]));
    expect(await readBlob(await cache.get({url: MODEL_URL}))).toEqual(model);

    // Truncated keyed section is not reused by an unkeyed put.
    entries.entries.set(hashedUrl, {
      body: new Uint8Array([1]),
      headers: new Headers(),
    });
    await cache.put({url: OTHER_URL}, new Blob([legacyModel]));
    expect(await readBlob(await cache.get({url: OTHER_URL}))).toEqual(
      legacyModel,
    );

    // Unkeyed section truncation recovered by unkeyed put.
    const unkeyedUrl = (await readManifest(OTHER_URL)).sections[0].url;
    expect(unkeyedUrl).not.toBe(hashedUrl);
    entries.entries.set(unkeyedUrl, {
      body: new Uint8Array([1]),
      headers: new Headers(),
    });
    expect(await cache.get({url: OTHER_URL})).toBeUndefined();
    await cache.put({url: OTHER_URL}, new Blob([legacyModel]));
    expect(await readBlob(await cache.get({url: OTHER_URL}))).toEqual(
      legacyModel,
    );
  });

  it('stores, reads, lists, and deletes a model with an empty section', async () => {
    const cache = createCacheApiModelCache();
    const synthetic = buildTestLitertlm([
      {begin: 256, end: 300, data: new Uint8Array(44).fill(7)},
      {begin: 256, end: 256},
    ]);

    await cache.put({url: MODEL_URL}, new Blob([synthetic]));

    expect(await readBlob(await cache.get({url: MODEL_URL}))).toEqual(
      synthetic,
    );
    expect((await cache.list()).map((m) => m.key)).toEqual([MODEL_URL]);
    expect(await cache.delete(MODEL_URL)).toBeTrue();
    expect(await sectionUrls()).toEqual([]);
  });

  it('fails put before reading the stream for an invalid source', async () => {
    const cache = createCacheApiModelCache();
    const source = new ControlledSource();

    await expectAsync(
      cache.put({url: 'hf://org/repo'}, source.stream),
    ).toBeRejectedWithError(/resolve/);

    expect(source.pulls).toBe(0);
    expect(source.cancelled).toBeTrue();
    expect((await defaultCache()).entries.size).toBe(0);
  });

  it('handles dot-segment cache keys safely', async () => {
    const cache = createCacheApiModelCache();
    await cache.put({url: MODEL_URL, cacheKey: '.'}, new Blob([model]));
    await cache.put({url: OTHER_URL, cacheKey: '..'}, new Blob([legacyModel]));

    expect((await cache.list()).map((m) => m.key)).toEqual(
      jasmine.arrayWithExactContents(['.', '..']),
    );
    expect(await cache.delete('.')).toBeTrue();
    expect(await readBlob(await cache.get({url: OTHER_URL, cacheKey: '..'})))
      .toEqual(legacyModel);
  });

  it('returns cached sections by hash', async () => {
    const cache = createCacheApiModelCache();
    await cache.put({url: MODEL_URL}, new Blob([legacyModel]));
    const [first] = (await readManifest(MODEL_URL)).sections;

    const found = await cache.getSections!([first.sha256, 'f'.repeat(64)]);

    expect([...found.keys()]).toEqual([first.sha256]);
    expect(await readBlob(found.get(first.sha256))).toEqual(
      legacyModel.slice(first.begin, first.end),
    );
  });

  it('requests persistent storage once, after the first write', async () => {
    const cache = createCacheApiModelCache();
    expect(storage.persistCalls).toBe(0);

    await cache.put({url: MODEL_URL}, new Blob([model]));
    expect(storage.persistCalls).toBe(1);

    await cache.put({url: OTHER_URL}, new Blob([model]));
    expect(storage.persistCalls).toBe(1);
  });

  it('does not request persistent storage if opted out', async () => {
    const cache = createCacheApiModelCache({persistentStorage: false});

    await cache.put({url: MODEL_URL}, new Blob([model]));

    expect(storage.persistCalls).toBe(0);
  });

  it('lets a write opt out of persistent storage', async () => {
    const cache = createCacheApiModelCache();

    await cache.put({url: MODEL_URL}, new Blob([model]), {
      persistentStorage: false,
    });
    expect(storage.persistCalls).toBe(0);

    await cache.put({url: OTHER_URL}, new Blob([model]));
    expect(storage.persistCalls).toBe(1);
  });

  it('lists cached models, skipping entries it does not know', async () => {
    const cache = createCacheApiModelCache();
    await cache.put(
      {url: MODEL_URL, sha256: 'ab'.repeat(32)},
      new Blob([model]),
    );
    await cache.put({url: 'models/other.litertlm'}, new Blob([legacyModel]));
    const entries = await defaultCache();
    await entries.put(MODEL_URL, new Response('not ours'));
    await entries.put(getManifestUrl('future'), new Response(FUTURE_MANIFEST));

    expect(await cache.list()).toEqual(
      jasmine.arrayWithExactContents([
        jasmine.objectContaining({
          key: 'ab'.repeat(32),
          url: MODEL_URL,
          sha256: 'ab'.repeat(32),
          size: model.length,
        }),
        jasmine.objectContaining({
          key: 'https://example.com/app/models/other.litertlm',
          url: 'https://example.com/app/models/other.litertlm',
          size: legacyModel.length,
        }),
      ]),
    );
  });

  it('deletes a model and the sections only it used', async () => {
    const cache = createCacheApiModelCache();
    await cache.put({url: MODEL_URL}, new Blob([model]));
    await cache.put({url: OTHER_URL}, new Blob([legacyModel]));

    expect(await cache.delete(OTHER_URL)).toBeTrue();

    expect(await cache.get({url: OTHER_URL})).toBeUndefined();
    expect((await sectionUrls()).length).toBe(sections.length);
    expect(await readBlob(await cache.get({url: MODEL_URL}))).toEqual(model);

    expect(await cache.delete(MODEL_URL)).toBeTrue();
    expect(await sectionUrls()).toEqual([]);
    expect(await cache.delete(MODEL_URL)).toBeFalse();
  });

  it('deletes unshared sections when overwriting a cached model', async () => {
    const cache = createCacheApiModelCache();
    const sharedBytes = new Uint8Array([1, 2, 3, 4]);
    const oldBytes = new Uint8Array([5, 6, 7, 8]);
    const newBytes = new Uint8Array([9, 10, 11, 12]);
    const v1 = buildTestLitertlm([
      {begin: 256, end: 260, data: sharedBytes},
      {begin: 264, end: 268, data: oldBytes},
    ]);
    const v2 = buildTestLitertlm([
      {begin: 256, end: 260, data: sharedBytes},
      {begin: 264, end: 268, data: newBytes},
    ]);
    const otherModel = buildTestLitertlm([
      {begin: 256, end: 260, data: sharedBytes},
    ]);

    await cache.put({url: MODEL_URL}, new Blob([v1]));
    await cache.put({url: OTHER_URL}, new Blob([otherModel]));
    const oldOnlyUrl = (await readManifest(MODEL_URL)).sections[1].url;

    await cache.put({url: MODEL_URL}, new Blob([v2]));

    expect(await sectionUrls()).not.toContain(oldOnlyUrl);
    expect((await sectionUrls()).length).toBe(2);
    expect(await readBlob(await cache.get({url: MODEL_URL}))).toEqual(v2);
    expect(await readBlob(await cache.get({url: OTHER_URL}))).toEqual(
      otherModel,
    );
  });

  it('deletes sections left over from an interrupted download', async () => {
    const cache = createCacheApiModelCache();
    await cache.put({url: MODEL_URL}, new Blob([model]));
    await expectAsync(
      cache.put(
        {url: OTHER_URL, size: model.length},
        streamOf(model.slice(0, sections[0].endOffset + 1), CHUNK_SIZE),
      ),
    ).toBeRejected();
    const entries = await defaultCache();
    await entries.put(getSectionUrl('f'.repeat(64)), new Response('orphan'));

    await cache.delete(MODEL_URL);

    expect(entries.entries.size).toBe(0);
  });

  it("doesn't delete sections if it can't read every manifest", async () => {
    const cache = createCacheApiModelCache();
    await cache.put({url: MODEL_URL}, new Blob([model]));
    const entries = await defaultCache();
    await entries.put(getManifestUrl('future'), new Response(FUTURE_MANIFEST));
    spyOn(console, 'warn');

    await cache.delete(MODEL_URL);

    expect((await sectionUrls()).length).toBe(sections.length);
    expect(console.warn).toHaveBeenCalled();
  });

  it('ignores a manifest concurrently deleted during garbage collection', async () => {
    const cache = createCacheApiModelCache();
    await cache.put({url: MODEL_URL}, new Blob([model]));
    await cache.put({url: OTHER_URL}, new Blob([legacyModel]));
    const entries = await defaultCache();
    const otherManifestUrl = getManifestUrl(OTHER_URL);
    const originalKeys = entries.keys.bind(entries);
    spyOn(entries, 'keys').and.callFake(async () => {
      const result = await originalKeys();
      // Simulate another tab deleting OTHER_URL right after cache.keys().
      entries.entries.delete(otherManifestUrl);
      return result;
    });
    spyOn(console, 'warn');

    await cache.delete(MODEL_URL);

    expect(console.warn).not.toHaveBeenCalled();
    expect(await sectionUrls()).toEqual([]);
  });

  it('waits for readers before deleting a model', async () => {
    const cache = createCacheApiModelCache();
    await cache.put({url: MODEL_URL}, new Blob([model]));
    let releaseReader!: () => void;
    void locks.request(
      getModelLockName(MODEL_URL),
      {mode: 'shared'},
      () =>
        new Promise<void>((resolve) => {
          releaseReader = resolve;
        }),
    );

    let deleted = false;
    const deletion = cache.delete(MODEL_URL).then((result) => {
      deleted = result;
    });
    await flush();
    expect(deleted).toBeFalse();
    expect(await cache.get({url: MODEL_URL})).toBeDefined();

    releaseReader();
    await deletion;
    expect(deleted).toBeTrue();
  });

  it('waits for writes before deleting unused sections', async () => {
    const cache = createCacheApiModelCache();
    await cache.put({url: MODEL_URL}, new Blob([model]));
    const source = new ControlledSource();
    const write = cache.put({url: OTHER_URL}, source.stream);
    source.enqueue(legacyModel.slice(0, sections[0].endOffset + 1));
    await flush();

    const deletion = cache.delete(MODEL_URL);
    await flush();
    expect(locks.heldMode(getCacheLockName('litertlm-models'))).toBe('shared');
    source.enqueue(legacyModel.slice(sections[0].endOffset + 1));
    source.close();
    await write;
    await deletion;

    expect(await readBlob(await cache.get({url: OTHER_URL}))).toEqual(
      legacyModel,
    );
  });

  describe('with Storage Buckets', () => {
    let storageBuckets: FakeStorageBucketManager;

    beforeEach(() => {
      storageBuckets = new FakeStorageBucketManager();
      setCacheEnvironmentForTesting({
        caches,
        storage,
        locks,
        storageBuckets,
        baseUrl: MODEL_URL,
      });
    });

    it('stores models in a bucket', async () => {
      const cache = createCacheApiModelCache();

      await cache.put({url: MODEL_URL}, new Blob([model]));

      expect(storageBuckets.openCalls).toEqual([
        {name: 'litertlm-models', options: {durability: 'strict'}},
      ]);
      const bucket = storageBuckets.buckets.get('litertlm-models')!;
      const bucketCache = await bucket.caches.open('litertlm-models');
      expect(bucketCache.entries.has(getManifestUrl(MODEL_URL))).toBeTrue();
      expect((await defaultCache()).entries.size).toBe(0);
    });

    it('persists the bucket after the first write', async () => {
      const cache = createCacheApiModelCache();

      await cache.put({url: MODEL_URL}, new Blob([model]));
      await cache.put({url: OTHER_URL}, new Blob([model]));

      expect(
        storageBuckets.buckets.get('litertlm-models')!.persistCalls,
      ).toBe(1);
      expect(storage.persistCalls).toBe(0);
    });

    it('persists each named bucket independently', async () => {
      const first = createCacheApiModelCache({cacheName: 'first-bucket'});
      const second = createCacheApiModelCache({cacheName: 'second-bucket'});

      await first.put({url: MODEL_URL}, new Blob([model]));
      await second.put({url: MODEL_URL}, new Blob([model]));

      expect(storageBuckets.buckets.get('first-bucket')!.persistCalls).toBe(1);
      expect(storageBuckets.buckets.get('second-bucket')!.persistCalls).toBe(1);
    });

    it('is the default cache', () => {
      const cache = getDefaultModelCache();

      expect(cache).toBeDefined();
      expect(cache!.name).toBe('litertlm-models');
      expect(getDefaultModelCache()).toBe(cache);

      resetModelCacheStateForTesting();
      const reset = getDefaultModelCache();
      expect(reset).toBeDefined();
      expect(reset).not.toBe(cache);
    });

    it('imports a model into the default cache', async () => {
      await importModel(MODEL_URL, new Blob([model]));

      const defaultModelCache = getDefaultModelCache()!;
      expect(
        await readBlob(await defaultModelCache.get({url: MODEL_URL})),
      ).toEqual(model);
      expect((await defaultModelCache.list()).map((m) => m.key)).toEqual([
        MODEL_URL,
      ]);
      expect(await defaultModelCache.delete(MODEL_URL)).toBeTrue();
      await defaultModelCache.clear();
      expect(await defaultModelCache.list()).toEqual([]);
    });
  });

  it('is not the default cache without Storage Buckets', () => {
    expect(getDefaultModelCache()).toBeUndefined();
  });

  it('imports a model into a given cache', async () => {
    const cache = createCacheApiModelCache({cacheName: 'imported'});

    await importModel({url: MODEL_URL}, streamOf(model, CHUNK_SIZE), {cache});

    expect(await readBlob(await cache.get({url: MODEL_URL}))).toEqual(model);
  });

  it('fails to import a model without a cache', async () => {
    const source = new ControlledSource();

    await expectAsync(
      importModel(MODEL_URL, source.stream),
    ).toBeRejectedWithError(/No model cache is available/);
    expect(source.cancelled).toBeTrue();
  });

  it('cancels the stream if importModel fails to compute a cache key', async () => {
    const cache = createCacheApiModelCache({cacheName: 'imported'});
    const source = new ControlledSource();

    await expectAsync(
      importModel('hf://org/repo', source.stream, {cache}),
    ).toBeRejectedWithError(/resolve/);
    expect(source.cancelled).toBeTrue();
  });

  it('holds the model lock exclusively during importModel and cancels on abort', async () => {
    const cache = createCacheApiModelCache({cacheName: 'imported'});
    let releaseReader!: () => void;
    void locks.request(
      getModelLockName(MODEL_URL),
      {mode: 'shared'},
      () =>
        new Promise<void>((resolve) => {
          releaseReader = resolve;
        }),
    );

    const controller = new AbortController();
    const abortedSource = new ControlledSource();
    const abortedImport = importModel(MODEL_URL, abortedSource.stream, {
      cache,
      signal: controller.signal,
    });
    await flush();
    controller.abort(new Error('stop'));
    await expectAsync(abortedImport).toBeRejectedWithError('stop');
    expect(abortedSource.cancelled).toBeTrue();

    let imported = false;
    const importPromise = importModel(MODEL_URL, new Blob([model]), {
      cache,
    }).then(() => {
      imported = true;
    });
    await flush();
    expect(imported).toBeFalse();

    releaseReader();
    await importPromise;
    expect(imported).toBeTrue();
    expect(await readBlob(await cache.get({url: MODEL_URL}))).toEqual(model);
  });

  it('reclaims orphaned unkeyed sections on put while keeping keyed sections', async () => {
    const cache = createCacheApiModelCache();
    const rawCache = await caches.open('litertlm-models');
    const orphanUnkeyed = createUnkeyedSectionUrl();
    const partialKeyed = getSectionUrl('ab'.repeat(32));
    await rawCache.put(orphanUnkeyed, new Response(new Uint8Array([1, 2, 3])));
    await rawCache.put(partialKeyed, new Response(new Uint8Array([4, 5, 6])));
    let orphanPresentAtQuotaCheck: boolean | undefined;
    spyOn(storage, 'estimate').and.callFake(async () => {
      orphanPresentAtQuotaCheck =
        (await rawCache.match(orphanUnkeyed)) !== undefined;
      return {quota: storage.quota, usage: storage.usage};
    });

    await cache.put({url: MODEL_URL}, new Blob([legacyModel]));

    expect(orphanPresentAtQuotaCheck).toBeFalse();
    expect(await rawCache.match(orphanUnkeyed)).toBeUndefined();
    expect(await rawCache.match(partialKeyed)).toBeDefined();
    expect(await readBlob(await cache.get({url: MODEL_URL}))).toEqual(
      legacyModel,
    );
  });

  it('skips orphan cleanup while another write holds the cache lock and retries after write', async () => {
    const cache = createCacheApiModelCache();
    const rawCache = await caches.open('litertlm-models');
    const inFlightUnkeyed = createUnkeyedSectionUrl();
    await rawCache.put(
      inFlightUnkeyed,
      new Response(new Uint8Array([9, 8, 7])),
    );

    let releaseOtherWriter!: () => void;
    const otherWriter = locks.request(
      getCacheLockName('litertlm-models'),
      {mode: 'shared'},
      () =>
        new Promise<void>((resolve) => {
          releaseOtherWriter = resolve;
        }),
    );

    // While the other writer holds the shared lock, put() does not block and
    // leaves the other writer's in-flight unkeyed entry intact.
    await cache.put({url: MODEL_URL}, new Blob([model]));
    expect(await rawCache.match(inFlightUnkeyed)).toBeDefined();

    // If the other writer releases its shared lock (e.g. tab closes) during a
    // concurrent put(), the post-write fallback reclaims the orphan.
    const anotherOrphan = createUnkeyedSectionUrl();
    await rawCache.put(anotherOrphan, new Response(new Uint8Array([3, 2, 1])));
    let releaseDyingWriter!: () => void;
    const dyingWriter = locks.request(
      getCacheLockName('litertlm-models'),
      {mode: 'shared'},
      () =>
        new Promise<void>((resolve) => {
          releaseDyingWriter = resolve;
        }),
    );
    releaseOtherWriter();
    await otherWriter;

    const fakeCache = await caches.open('litertlm-models');
    let released = false;
    fakeCache.beforePutChunk = async () => {
      if (!released) {
        released = true;
        releaseDyingWriter();
        await dyingWriter;
      }
    };
    await cache.put({url: OTHER_URL}, new Blob([legacyModel]));
    expect(await rawCache.match(inFlightUnkeyed)).toBeUndefined();
    expect(await rawCache.match(anotherOrphan)).toBeUndefined();
    expect(await readBlob(await cache.get({url: OTHER_URL}))).toEqual(
      legacyModel,
    );
  });

  it('clears all models and orphaned sections while preserving unrelated entries', async () => {
    const cache = createCacheApiModelCache();
    await cache.put({url: MODEL_URL}, new Blob([model]));
    await cache.put({url: OTHER_URL}, new Blob([legacyModel]));
    const entries = await defaultCache();
    await entries.put(getSectionUrl('f'.repeat(64)), new Response('partial'));
    await entries.put(createUnkeyedSectionUrl(), new Response('orphan'));
    const unrelatedUrl = 'https://example.com/unrelated.litertlm';
    await entries.put(unrelatedUrl, new Response('keep'));

    await cache.clear();

    expect(await cache.list()).toEqual([]);
    expect(await cache.get({url: MODEL_URL})).toBeUndefined();
    expect(await cache.get({url: OTHER_URL})).toBeUndefined();
    expect(await sectionUrls()).toEqual([]);
    expect([...entries.entries.keys()]).toEqual([unrelatedUrl]);
  });

  it('clears partial keyed and unkeyed sections when no manifests exist', async () => {
    const cache = createCacheApiModelCache();
    const entries = await defaultCache();
    await entries.put(getSectionUrl('a'.repeat(64)), new Response('partial'));
    await entries.put(createUnkeyedSectionUrl(), new Response('orphan'));

    await cache.clear();

    expect(entries.entries.size).toBe(0);

    // Clearing an already-empty cache succeeds cleanly.
    await cache.clear();
    expect(entries.entries.size).toBe(0);
  });

  it('waits for readers and writes in progress during clear()', async () => {
    const cache = createCacheApiModelCache();
    await cache.put({url: MODEL_URL}, new Blob([model]));
    let releaseReader!: () => void;
    void locks.request(
      getModelLockName(MODEL_URL),
      {mode: 'shared'},
      () =>
        new Promise<void>((resolve) => {
          releaseReader = resolve;
        }),
    );

    const source = new ControlledSource();
    const write = cache.put({url: OTHER_URL}, source.stream);
    source.enqueue(legacyModel.slice(0, sections[0].endOffset + 1));
    await flush();

    let cleared = false;
    const clearing = cache.clear().then(() => {
      cleared = true;
    });
    await flush();
    expect(cleared).toBeFalse();
    expect(await cache.get({url: MODEL_URL})).toBeDefined();

    releaseReader();
    await flush();
    // Manifest for MODEL_URL is deleted, but GC waits for the in-flight write.
    expect(await cache.get({url: MODEL_URL})).toBeUndefined();
    expect(cleared).toBeFalse();

    source.enqueue(legacyModel.slice(sections[0].endOffset + 1));
    source.close();
    await write;
    await clearing;

    expect(cleared).toBeTrue();
    expect(await readBlob(await cache.get({url: OTHER_URL}))).toEqual(
      legacyModel,
    );
  });
});
