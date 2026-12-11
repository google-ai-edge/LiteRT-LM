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

import {HASH_YIELD_INTERVAL, SectionHasher, yieldToEventLoop} from './section_hasher.js';

async function subtleSha256(data: Uint8Array<ArrayBuffer>): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', data);
  return Array.from(new Uint8Array(digest), (b) =>
    b.toString(16).padStart(2, '0'),
  ).join('');
}

function randomBytes(size: number): Uint8Array<ArrayBuffer> {
  const data = new Uint8Array(size);
  for (let i = 0; i < size; i += 65536) {
    crypto.getRandomValues(data.subarray(i, Math.min(i + 65536, size)));
  }
  return data;
}

describe('SectionHasher', () => {
  it('hashes data in pieces', async () => {
    const data = randomBytes(3 * HASH_YIELD_INTERVAL + 100);
    const hasher = await SectionHasher.create();

    await hasher.update(data.subarray(0, 100));
    await hasher.update(data.subarray(100));

    expect(hasher.digestHex()).toBe(await subtleSha256(data));
  });

  it('yields to the event loop while hashing', async () => {
    const data = randomBytes(2 * HASH_YIELD_INTERVAL);
    const hasher = await SectionHasher.create();
    let ticks = 0;
    let done = false;
    const tick = async () => {
      while (!done) {
        await yieldToEventLoop();
        if (done) break;
        ticks++;
      }
    };
    const ticking = tick();

    await hasher.update(data);
    done = true;
    await ticking;
    hasher.delete();

    expect(ticks).toBeGreaterThan(0);
  });

  it('rejects overlapping update() or digestHex() while an update is in progress', async () => {
    const data = randomBytes(HASH_YIELD_INTERVAL);
    const hasher = await SectionHasher.create();

    const firstUpdate = hasher.update(data);

    await expectAsync(hasher.update(new Uint8Array(1))).toBeRejectedWithError(
      /already|in progress/,
    );
    expect(() => hasher.digestHex()).toThrowError(/in progress/);

    await firstUpdate;
    expect(hasher.digestHex()).toBe(await subtleSha256(data));
  });
});

describe('yieldToEventLoop', () => {
  it('runs after pending promise callbacks', async () => {
    const order: string[] = [];

    const yielded = yieldToEventLoop().then(() => {
      order.push('yield');
    });
    void Promise.resolve().then(() => {
      order.push('microtask');
    });
    await yielded;

    expect(order).toEqual(['microtask', 'yield']);
  });
});
