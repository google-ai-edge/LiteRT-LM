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

import {setCacheEnvironmentForTesting} from './environment.js';
import {HuggingFaceFile} from './hugging_face.js';
import {isGpuModelFile, resolveHuggingFaceSource, selectModelFile} from './hugging_face_selection.js';

function files(...paths: string[]): HuggingFaceFile[] {
  return paths.map((path) => ({path, size: 1}));
}

describe('selectModelFile', () => {
  function select(paths: string[], repo = 'org/repo'): string | undefined {
    return selectModelFile(files(...paths), repo)?.file.path;
  }

  it('prefers a -gpu.litertlm file', () => {
    expect(select(['name.litertlm', 'name-gpu.litertlm'])).toBe(
      'name-gpu.litertlm',
    );
    expect(select(['README.md', 'name_int8.litertlm'])).toBe(
      'name_int8.litertlm',
    );
  });

  it('never chooses hardware-specific or old -web files', () => {
    expect(
      select([
        'name-web.litertlm',
        'name_Google_Tensor_G5.litertlm',
        'name_NPU_Uncompiled.litertlm',
      ]),
    ).toBeUndefined();
  });

  it('prefers the file named after the repo, then model.litertlm', () => {
    expect(
      select(['other.litertlm', 'model.litertlm', 'gemma.litertlm'], 'g/gemma'),
    ).toBe('gemma.litertlm');
    expect(select(['other.litertlm', 'model.litertlm'])).toBe(
      'model.litertlm',
    );
  });

  it('lists the other files that could have been chosen', () => {
    const choice = selectModelFile(
      files('b-gpu.litertlm', 'a-gpu.litertlm', 'a.litertlm'),
      'org/repo',
    );

    expect(choice!.file.path).toBe('a-gpu.litertlm');
    expect(choice!.others.map((file) => file.path)).toEqual([
      'b-gpu.litertlm',
    ]);
  });

  it('only chooses files that pass the filter', () => {
    const paths = ['name.litertlm', 'name-gpu.litertlm'];

    expect(
      selectModelFile(files(...paths), 'org/repo', {
        filter: (file) => !isGpuModelFile(file.path),
      })!.file.path,
    ).toBe('name.litertlm');
  });
});

describe('resolveHuggingFaceSource', () => {
  const COMMIT = 'c0ffee'.padEnd(40, '0');
  const WEB_COMMIT = 'beef'.padEnd(40, '0');
  const SHA256 = 'ab'.repeat(32);
  const GPU_SHA256 = 'cd'.repeat(32);
  let routes: Map<string, () => Response>;
  let requested: string[];

  function revisionUrl(repo: string, revision: string): string {
    return (
      `https://huggingface.co/api/models/${repo}/revision/${revision}` +
      '?blobs=true'
    );
  }

  function revision(commit: string) {
    return () =>
      new Response(
        JSON.stringify({
          sha: commit,
          siblings: [
            {rfilename: 'model.litertlm', lfs: {sha256: SHA256, size: 1000}},
            {
              rfilename: 'model-gpu.litertlm',
              lfs: {sha256: GPU_SHA256, size: 2000},
            },
          ],
        }),
      );
  }

  beforeEach(() => {
    requested = [];
    routes = new Map([
      [revisionUrl('org/repo', 'main'), revision(COMMIT)],
      [revisionUrl('litert-community/repo', 'main'), revision(COMMIT)],
      [revisionUrl('litert-community/repo', 'web'), revision(WEB_COMMIT)],
    ]);
    setCacheEnvironmentForTesting({
      fetch: async (url: string) => {
        requested.push(url);
        const route = routes.get(url);
        if (route) return route();
        return new Response('{}', {
          status: 404,
          headers: {'X-Error-Code': 'RevisionNotFound'},
        });
      },
    });
    spyOn(console, 'warn');
  });

  afterEach(() => {
    setCacheEnvironmentForTesting();
  });

  it('resolves to the default file at the current commit', async () => {
    const {source, huggingFace} = await resolveHuggingFaceSource({
      url: 'hf://org/repo',
    });

    expect(source).toEqual({
      url:
        'https://huggingface.co/org/repo/resolve/' +
        `${COMMIT}/model-gpu.litertlm`,
      size: 2000,
      sha256: GPU_SHA256,
    });
    expect(huggingFace.path).toBe('model-gpu.litertlm');
    expect(requested).toEqual([revisionUrl('org/repo', 'main')]);
  });

  it('looks up litert-community models on the web branch first', async () => {
    const {source} = await resolveHuggingFaceSource({
      url: 'hf://litert-community/repo',
    });

    expect(source.url).toContain(`/resolve/${WEB_COMMIT}/`);
  });

  it('keeps the token and cache key, and checks sha256 and size', async () => {
    const {source} = await resolveHuggingFaceSource({
      url: 'hf://org/repo/model.litertlm',
      accessToken: 'token',
      cacheKey: 'key',
      sha256: SHA256.toUpperCase(),
      size: 1000,
    });

    expect(source).toEqual(
      jasmine.objectContaining({
        accessToken: 'token',
        cacheKey: 'key',
        sha256: SHA256,
      }),
    );
    await expectAsync(
      resolveHuggingFaceSource({url: 'hf://org/repo', sha256: SHA256}),
    ).toBeRejectedWithError(/has SHA-256/);
    await expectAsync(
      resolveHuggingFaceSource({url: 'hf://org/repo', size: 5}),
    ).toBeRejectedWithError(/is 2000 bytes, not 5 bytes/);
  });

  it('uses source.sha256 when the resolved file has no LFS hash', async () => {
    routes.set(
      revisionUrl('org/non-lfs', 'main'),
      () =>
        new Response(
          JSON.stringify({
            sha: COMMIT,
            siblings: [{rfilename: 'small.litertlm', size: 123}],
          }),
        ),
    );

    const {source} = await resolveHuggingFaceSource({
      url: 'hf://org/non-lfs/small.litertlm',
      sha256: SHA256.toUpperCase(),
    });

    expect(source.sha256).toBe(SHA256);
  });

  it('says what the filter selects if no file matches', async () => {
    await expectAsync(
      resolveHuggingFaceSource(
        {url: 'hf://org/repo'},
        {filter: () => false, filterDescription: 'Backend.NPU'},
      ),
    ).toBeRejectedWithError(/no suitable model file for Backend.NPU/);
  });

  it('rejects when a repo has no .litertlm files', async () => {
    routes.set(
      revisionUrl('org/empty', 'main'),
      () =>
        new Response(
          JSON.stringify({
            sha: COMMIT,
            siblings: [{rfilename: 'README.md', size: 10}],
          }),
        ),
    );

    await expectAsync(
      resolveHuggingFaceSource({url: 'hf://org/empty'}),
    ).toBeRejectedWithError(/has no \.litertlm model file$/);
    await expectAsync(
      resolveHuggingFaceSource(
        {url: 'hf://org/empty'},
        {filterDescription: 'Backend.NPU'},
      ),
    ).toBeRejectedWithError(/has no \.litertlm model file for Backend\.NPU$/);
  });

  it('rejects an invalid URI', async () => {
    await expectAsync(
      resolveHuggingFaceSource({url: 'hf://org'}),
    ).toBeRejectedWithError(/Invalid Hugging Face model URI/);
  });

  it('rejects immediately if the signal is already aborted', async () => {
    const controller = new AbortController();
    controller.abort(new Error('cancelled'));

    await expectAsync(
      resolveHuggingFaceSource(
        {url: 'hf://invalid'},
        {signal: controller.signal},
      ),
    ).toBeRejectedWithError('cancelled');
    expect(requested).toEqual([]);
  });
});
