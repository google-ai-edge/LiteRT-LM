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

import {composeModelBlob, createUnkeyedSectionUrl, decodeBase64, encodeBase64, getCachedModelInfo, getKeyFromManifestUrl, getManifestUrl, getSectionUrl, getSha256FromSectionUrl, isSectionUrl, isUnkeyedSectionUrl, MANIFEST_FORMAT, MANIFEST_VERSION, type ModelManifest, parseManifest} from './model_manifest.js';

const SHA_A = 'a'.repeat(64);
const SHA_B = 'b'.repeat(64);

function createManifest(): ModelManifest {
  return {
    format: MANIFEST_FORMAT,
    version: MANIFEST_VERSION,
    key: 'key',
    url: 'https://example.com/m.litertlm',
    size: 16,
    storedAt: '2026-11-18T00:00:00.000Z',
    header: encodeBase64(new Uint8Array([1, 2, 3])),
    sections: [
      {
        index: 1,
        begin: 4,
        end: 6,
        sha256: SHA_A,
        embeddedSha256: true,
        url: getSectionUrl(SHA_A),
      },
      {
        index: 0,
        begin: 8,
        end: 12,
        sha256: SHA_B,
        embeddedSha256: false,
        url: createUnkeyedSectionUrl(),
      },
    ],
  };
}

describe('model manifest', () => {
  it('maps cache keys to manifest URLs and back', () => {
    for (const key of [
      SHA_A,
      'my key/with?odd#chars',
      'https://x.com/m',
      '.',
      '..',
      '',
    ]) {
      const url = new Request(getManifestUrl(key)).url;
      expect(getKeyFromManifestUrl(url)).toBe(key);
      expect(isSectionUrl(url)).toBeFalse();
    }
    expect(getKeyFromManifestUrl(getSectionUrl(SHA_A))).toBeUndefined();
    expect(getKeyFromManifestUrl('https://x.com/m')).toBeUndefined();
    expect(
      getKeyFromManifestUrl(`${getManifestUrl('')}bad%E0%A4%A`),
    ).toBeUndefined();
  });

  it('keys section URLs by SHA-256, if known', () => {
    expect(getSha256FromSectionUrl(getSectionUrl(SHA_A))).toBe(SHA_A);
    expect(isUnkeyedSectionUrl(getSectionUrl(SHA_A))).toBeFalse();
    const unkeyed = createUnkeyedSectionUrl();
    expect(isSectionUrl(unkeyed)).toBeTrue();
    expect(isUnkeyedSectionUrl(unkeyed)).toBeTrue();
    expect(unkeyed).toMatch(
      /^https:\/\/litertlm-model-cache\.invalid\/section\/u\/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i,
    );
    expect(getSha256FromSectionUrl(unkeyed)).toBeUndefined();
    expect(createUnkeyedSectionUrl()).not.toBe(unkeyed);
    expect(isSectionUrl(getManifestUrl(SHA_A))).toBeFalse();
    expect(isUnkeyedSectionUrl(getManifestUrl(SHA_A))).toBeFalse();
  });

  it('parses a valid manifest', () => {
    const manifest = createManifest();

    expect(parseManifest(JSON.parse(JSON.stringify(manifest)))).toEqual(
      manifest,
    );
  });

  it('parses a manifest with an empty section', () => {
    const manifest = createManifest();
    manifest.sections = [{...manifest.sections[0], begin: 4, end: 4}];

    expect(parseManifest(JSON.parse(JSON.stringify(manifest)))).toEqual(
      manifest,
    );
  });

  it('rejects manifests it does not understand', () => {
    const invalid: Array<(manifest: ModelManifest) => unknown> = [
      () => null,
      () => 'manifest',
      (m) => ({...m, format: 'other'}),
      (m) => ({...m, version: 2}),
      (m) => ({...m, size: -1}),
      (m) => ({...m, size: 11}),
      (m) => ({...m, key: undefined}),
      (m) => ({...m, header: '!'}),
      (m) => ({...m, hfRepo: 1}),
      (m) => ({...m, sections: {}}),
      (m) => ({...m, sections: [null]}),
      (m) => ({...m, sections: [{...m.sections[0], index: -1}]}),
      // Overlaps the header.
      (m) => ({...m, sections: [{...m.sections[0], begin: 2}]}),
      // Out of order.
      (m) => ({...m, sections: [m.sections[1], m.sections[0]]}),
      (m) => ({...m, sections: [{...m.sections[0], end: 3}]}),
      (m) => ({...m, sections: [{...m.sections[0], sha256: 'A'.repeat(64)}]}),
      (m) => ({...m, sections: [{...m.sections[0], url: 'https://x.com/s'}]}),
      (m) => ({...m, sections: [{...m.sections[0], embeddedSha256: 1}]}),
    ];

    for (const makeInvalid of invalid) {
      expect(parseManifest(makeInvalid(createManifest())))
        .withContext(String(makeInvalid))
        .toBeUndefined();
    }
  });

  it('composes the model from its header, sections, and zero padding', async () => {
    const blob = composeModelBlob(createManifest(), [
      new Blob([new Uint8Array([4, 5])]),
      new Blob([new Uint8Array([8, 9, 10, 11])]),
    ]);

    expect(blob.type).toBe('application/octet-stream');
    expect(new Uint8Array(await blob.arrayBuffer())).toEqual(
      new Uint8Array([1, 2, 3, 0, 4, 5, 0, 0, 8, 9, 10, 11, 0, 0, 0, 0]),
    );
  });

  it('composes large zero-padded regions in chunks', async () => {
    const manifest = createManifest();
    const gapEnd = 200_000;
    const totalSize = 300_000;
    manifest.size = totalSize;
    manifest.sections = [{...manifest.sections[0], begin: gapEnd, end: gapEnd + 2}];

    const blob = composeModelBlob(manifest, [new Blob([new Uint8Array([9, 8])])]);
    const bytes = new Uint8Array(await blob.arrayBuffer());

    expect(bytes.length).toBe(totalSize);
    expect(bytes.subarray(0, 3)).toEqual(new Uint8Array([1, 2, 3]));
    expect(bytes.subarray(3, gapEnd).every((b) => b === 0)).toBeTrue();
    expect(bytes.subarray(gapEnd, gapEnd + 2)).toEqual(new Uint8Array([9, 8]));
    expect(bytes.subarray(gapEnd + 2).every((b) => b === 0)).toBeTrue();
  });

  it('reports the cached model info', () => {
    const manifest = {
      ...createManifest(),
      sha256: SHA_A,
      hfRepo: 'org/repo',
      hfPath: 'm.litertlm',
      hfRevision: 'c0ffee',
    };

    expect(getCachedModelInfo(manifest)).toEqual({
      key: 'key',
      url: 'https://example.com/m.litertlm',
      sha256: SHA_A,
      size: 16,
      storedAt: new Date('2026-11-18T00:00:00.000Z'),
      hfRepo: 'org/repo',
      hfPath: 'm.litertlm',
      hfRevision: 'c0ffee',
    });
    expect(
      getCachedModelInfo({...createManifest(), storedAt: 'not a date'}),
    ).not.toEqual(jasmine.objectContaining({storedAt: jasmine.anything()}));
  });

  it('round-trips base64', () => {
    const bytes = Uint8Array.from({length: 100000}, (_, i) => i % 256);

    expect(decodeBase64(encodeBase64(bytes))).toEqual(bytes);
    expect(encodeBase64(new Uint8Array([0, 255]))).toBe('AP8=');
  });
});
