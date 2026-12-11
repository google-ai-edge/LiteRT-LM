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

import {getLitertlmHeaderPrefixSize} from './model_cache_wasm.js';
import {isAllZero, MAX_HEADER_SIZE, readModelLayout} from './model_layout.js';
import {buildTestLitertlm} from './testing/fakes.js';

const MODEL_URL = '/testdata/test_embedding_external_weights.litertlm';

describe('readModelLayout', () => {
  let model: Uint8Array<ArrayBuffer>;

  beforeAll(async () => {
    const response = await fetch(MODEL_URL);
    expect(response.ok).toBeTrue();
    model = new Uint8Array(await response.arrayBuffer());
  });

  it('reads the header region and the sorted sections', async () => {
    const requests: number[] = [];

    const layout = await readModelLayout(async (size) => {
      requests.push(size);
      return model.subarray(0, size);
    }, model.length);

    expect(requests[0]).toBe(await getLitertlmHeaderPrefixSize());
    expect(requests.length).toBeLessThanOrEqual(3);
    for (let i = 1; i < requests.length; i++) {
      expect(requests[i]).toBeGreaterThan(requests[i - 1]);
    }
    expect(layout.sections.length).toBeGreaterThan(1);
    expect(layout.header).toEqual(
      model.subarray(0, layout.sections[0].beginOffset),
    );
    for (let i = 1; i < layout.sections.length; i++) {
      expect(layout.sections[i].beginOffset).toBeGreaterThanOrEqual(
        layout.sections[i - 1].endOffset,
      );
    }
  });

  it('only asks for more bytes when needed', async () => {
    const requests: number[] = [];

    const layout = await readModelLayout(async (size) => {
      requests.push(size);
      // Return more than asked for, like a 64 KiB range request.
      return model.subarray(0, Math.max(size, 65536));
    });

    expect(requests).toEqual([await getLitertlmHeaderPrefixSize()]);
    expect(layout.header.length).toBe(layout.sections[0].beginOffset);
  });

  it('rejects a header end offset above MAX_HEADER_SIZE', async () => {
    const prefix = model.slice(0, await getLitertlmHeaderPrefixSize());
    // Set the little-endian uint64 header end offset at byte 24.
    const view = new DataView(prefix.buffer);
    view.setUint32(24, MAX_HEADER_SIZE + 1, /* littleEndian= */ true);
    view.setUint32(28, 0, /* littleEndian= */ true);
    const requests: number[] = [];

    await expectAsync(
      readModelLayout(async (size) => {
        requests.push(size);
        return prefix;
      }),
    ).toBeRejectedWithError(/too large/);
    expect(requests.length).toBe(1);
  });

  it('rejects a header end offset past the end of the file', async () => {
    await expectAsync(
      readModelLayout(async (size) => model.subarray(0, size), 100),
    ).toBeRejectedWithError(/too large/);
  });

  it('copies the header', async () => {
    const prefix = model.slice(0, 65536);

    const layout = await readModelLayout(async () => prefix);
    prefix.fill(0);

    expect(layout.header).toEqual(
      model.subarray(0, layout.sections[0].beginOffset),
    );
  });

  it('rejects a section past the end of the file', async () => {
    await expectAsync(
      readModelLayout(async (size) => model.subarray(0, size), 4096),
    ).toBeRejectedWithError(/after the end of the 4096 byte file/);
  });

  it('rejects a file that is not a .litertlm file', async () => {
    await expectAsync(
      readModelLayout(async (size) => new Uint8Array(size)),
    ).toBeRejectedWithError(/Invalid .litertlm header/);
  });

  it('rejects a .litertlm file with no sections', async () => {
    const empty = buildTestLitertlm([]);

    await expectAsync(
      readModelLayout(async (size) => empty.subarray(0, size), empty.length),
    ).toBeRejectedWithError(/no sections/);
  });

  it('orders empty sections before non-empty sections at the same offset', async () => {
    const synthetic = buildTestLitertlm([
      {begin: 256, end: 300, data: new Uint8Array(44).fill(7)},
      {begin: 256, end: 256},
    ]);

    const layout = await readModelLayout(
      async (size) => synthetic.subarray(0, size),
      synthetic.length,
    );

    expect(layout.sections.map((s) => [s.beginOffset, s.endOffset])).toEqual([
      [256, 256],
      [256, 300],
    ]);
    await expectAsync(
      readModelLayout(
        async (size) => synthetic.subarray(0, size),
        280,
      ),
    ).toBeRejectedWithError(/after the end of the 280 byte file/);
  });

  it('rejects a header region truncated before the first section', async () => {
    const synthetic = buildTestLitertlm([{begin: 512, end: 520}], 520);
    const truncated = synthetic.subarray(0, 400);

    await expectAsync(
      readModelLayout(async (size) => truncated.subarray(0, size)),
    ).toBeRejectedWithError(/ended after 400 bytes, before the first section/);
  });

  it('rejects a header that changes between prefix reads', async () => {
    const synthetic = buildTestLitertlm([{begin: 512, end: 520}], 520);
    const mutated = synthetic.slice();
    mutated[0] ^= 0xff;
    let calls = 0;

    await expectAsync(
      readModelLayout(async (size) => {
        calls++;
        return (calls >= 3 ? mutated : synthetic).subarray(0, size);
      }),
    ).toBeRejectedWithError(/header changed between reads/);
  });

  it('rejects negative, NaN, infinite, and non-integer fileSize', async () => {
    for (const badSize of [-1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
      await expectAsync(
        readModelLayout(async (size) => model.subarray(0, size), badSize),
      ).toBeRejectedWithError(RangeError);
    }
  });
});

describe('isAllZero', () => {
  it('checks whether all bytes are zero', () => {
    expect(isAllZero(new Uint8Array(0))).toBeTrue();
    expect(isAllZero(new Uint8Array(100))).toBeTrue();
    const bytes = new Uint8Array(100);
    bytes[99] = 1;
    expect(isAllZero(bytes)).toBeFalse();
  });
});
