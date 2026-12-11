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

import {createSha256, getLitertlmHeaderPrefixSize, loadModelCacheWasm, parseLitertlmSections, readLitertlmHeaderEndOffset, SHA256_COPY_SIZE} from './model_cache_wasm.js';

const MODEL_URL = '/testdata/test_embedding_external_weights.litertlm';

async function fetchBytes(url: string): Promise<Uint8Array<ArrayBuffer>> {
  const response = await fetch(url);
  expect(response.ok).toBeTrue();
  return new Uint8Array(await response.arrayBuffer());
}

function randomBytes(size: number): Uint8Array<ArrayBuffer> {
  const data = new Uint8Array(size);
  // getRandomValues() fills at most 64 KiB at a time.
  for (let i = 0; i < size; i += 65536) {
    crypto.getRandomValues(data.subarray(i, Math.min(i + 65536, size)));
  }
  return data;
}

async function subtleSha256(data: Uint8Array<ArrayBuffer>): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', data);
  return Array.from(new Uint8Array(digest), (b) =>
    b.toString(16).padStart(2, '0'),
  ).join('');
}

async function sha256(...chunks: Uint8Array[]): Promise<string> {
  const hash = await createSha256();
  for (const chunk of chunks) hash.update(chunk);
  return hash.digestHex();
}

describe('model cache Wasm module', () => {
  let model: Uint8Array<ArrayBuffer>;

  beforeAll(async () => {
    model = await fetchBytes(MODEL_URL);
  });

  it('is instantiated once', async () => {
    const promise = loadModelCacheWasm();
    expect(loadModelCacheWasm()).toBe(promise);
    expect(await promise).toBe(await loadModelCacheWasm());
  });

  describe('createSha256', () => {
    it('hashes known vectors', async () => {
      const encoder = new TextEncoder();
      expect(await sha256()).toBe(
        'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
      );
      expect(await sha256(encoder.encode('abc'))).toBe(
        'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
      );
      expect(
        await sha256(
          encoder.encode(
            'abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq',
          ),
        ),
      ).toBe(
        '248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1',
      );
      expect(await sha256(new Uint8Array(1_000_000).fill(0x61))).toBe(
        'cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0',
      );
    });

    it('hashes chunks larger than the copy size', async () => {
      const data = randomBytes(2 * SHA256_COPY_SIZE + 12345);

      expect(await sha256(data)).toBe(await subtleSha256(data));
    });

    it('hashes many chunks of different sizes', async () => {
      const data = randomBytes(SHA256_COPY_SIZE + 4096);
      const chunks: Uint8Array[] = [];
      let offset = 0;
      for (const size of [0, 1, 63, 64, 65, 1000, SHA256_COPY_SIZE]) {
        chunks.push(data.subarray(offset, offset + size));
        offset += size;
      }
      chunks.push(data.subarray(offset));

      expect(await sha256(...chunks)).toBe(await subtleSha256(data));
    });

    it('hashes independently of other hashes', async () => {
      const first = await createSha256();
      const second = await createSha256();
      first.update(new TextEncoder().encode('ab'));
      second.update(new TextEncoder().encode('xyz'));
      first.update(new TextEncoder().encode('c'));

      expect(first.digestHex()).toBe(
        'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
      );
      second.delete();
    });

    it('cannot be used after digestHex() or delete()', async () => {
      const digested = await createSha256();
      digested.digestHex();
      expect(() => {
        digested.update(new Uint8Array(1));
      }).toThrowError(/already digested or deleted/);
      expect(() => digested.digestHex()).toThrowError(
        /already digested or deleted/,
      );
      digested.delete();

      const deleted = await createSha256();
      deleted.delete();
      deleted.delete();
      expect(() => deleted.digestHex()).toThrowError(
        /already digested or deleted/,
      );
    });

    it('does not free the native hasher on delete() after digestHex()', async () => {
      const module = await loadModelCacheWasm();
      const deleteSpy = spyOn(
        module,
        '_litertlm_sha256_delete',
      ).and.callThrough();
      const hasher = await createSha256();

      hasher.digestHex();
      hasher.delete();

      expect(deleteSpy).not.toHaveBeenCalled();
    });

    it('frees the native hasher once on repeated delete()', async () => {
      const module = await loadModelCacheWasm();
      const deleteSpy = spyOn(
        module,
        '_litertlm_sha256_delete',
      ).and.callThrough();
      const hasher = await createSha256();

      hasher.delete();
      hasher.delete();

      expect(deleteSpy).toHaveBeenCalledTimes(1);
    });
  });

  describe('readLitertlmHeaderEndOffset', () => {
    it('gets the prefix size from the module', async () => {
      expect(await getLitertlmHeaderPrefixSize()).toBe(32);
    });

    it('reads the header end offset from the prefix', async () => {
      const prefixSize = await getLitertlmHeaderPrefixSize();
      const headerEnd = await readLitertlmHeaderEndOffset(
        model.subarray(0, prefixSize),
      );

      expect(headerEnd).toBeGreaterThan(prefixSize);
      expect(headerEnd).toBeLessThan(model.length);
      // Extra bytes are ignored.
      expect(await readLitertlmHeaderEndOffset(model)).toBe(headerEnd);
    });

    it('rejects a short prefix', async () => {
      await expectAsync(
        readLitertlmHeaderEndOffset(model.subarray(0, 8)),
      ).toBeRejectedWithError(/Invalid .litertlm header/);
    });

    it('rejects a file that is not a .litertlm file', async () => {
      await expectAsync(
        readLitertlmHeaderEndOffset(new Uint8Array(64)),
      ).toBeRejectedWithError(/Invalid .litertlm header/);
    });
  });

  describe('parseLitertlmSections', () => {
    it('parses sections whose hashes match their bytes', async () => {
      const headerEnd = await readLitertlmHeaderEndOffset(model);
      const sections = await parseLitertlmSections(
        model.subarray(0, headerEnd),
      );

      expect(sections.length).toBeGreaterThan(1);
      expect(sections.map((section) => section.index)).toEqual(
        sections.map((_, i) => i),
      );
      let hashed = 0;
      for (const section of sections) {
        expect(section.beginOffset).toBeGreaterThanOrEqual(headerEnd);
        expect(section.endOffset).toBeGreaterThan(section.beginOffset);
        expect(section.endOffset).toBeLessThanOrEqual(model.length);
        const bytes = model.subarray(section.beginOffset, section.endOffset);
        const expected = await subtleSha256(bytes);
        expect(await sha256(bytes)).toBe(expected);
        if (section.sha256) {
          expect(section.sha256).toBe(expected);
          hashed++;
        }
      }
      expect(hashed).toBeGreaterThan(0);
    });

    it('rejects a truncated header', async () => {
      const headerEnd = await readLitertlmHeaderEndOffset(model);

      await expectAsync(
        parseLitertlmSections(model.subarray(0, headerEnd - 1)),
      ).toBeRejectedWithError(/Invalid .litertlm header/);
    });
  });

  describe('when the module runs out of memory', () => {
    it('fails if malloc returns 0', async () => {
      const module = await loadModelCacheWasm();
      spyOn(module, '_malloc').and.returnValue(0);

      await expectAsync(
        readLitertlmHeaderEndOffset(model),
      ).toBeRejectedWithError(/ran out of memory allocating/);
      const hash = await createSha256();
      expect(() => {
        hash.update(new Uint8Array(10));
      }).toThrowError(/ran out of memory allocating/);
      expect(() => hash.digestHex()).toThrowError(
        /ran out of memory allocating/,
      );
      hash.delete();
    });

    it('fails if a function returns a null result', async () => {
      const module = await loadModelCacheWasm();
      spyOn(module, '_litertlm_parse_sections').and.returnValue(0);

      await expectAsync(parseLitertlmSections(model)).toBeRejectedWithError(
        /ran out of memory returning a result/,
      );
    });

    it('fails if it cannot create a hash', async () => {
      const module = await loadModelCacheWasm();
      spyOn(module, '_litertlm_sha256_create').and.returnValue(0);

      await expectAsync(createSha256()).toBeRejectedWithError(
        /ran out of memory creating a SHA-256 hash/,
      );
    });
  });
});
