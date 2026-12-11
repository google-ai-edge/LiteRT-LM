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

import {createSha256, type Sha256, SHA256_COPY_SIZE} from './model_cache_wasm.js';

/**
 * Bytes hashed between yields to the event loop. At about 120 MiB/s, this
 * blocks the thread for about 30 ms at a time.
 */
export const HASH_YIELD_INTERVAL = 4 << 20;

/**
 * Yields to the event loop with a macrotask. Unlike `setTimeout()`, a
 * `MessageChannel` message isn't throttled in background tabs.
 */
export function yieldToEventLoop(): Promise<void> {
  return new Promise((resolve) => {
    const channel = new MessageChannel();
    channel.port1.onmessage = () => {
      channel.port1.close();
      channel.port2.close();
      resolve();
    };
    channel.port2.postMessage(undefined);
  });
}

/**
 * An incremental SHA-256 hash of a large amount of data, e.g. a model
 * section, that hashes on the calling thread without blocking it for long.
 */
export class SectionHasher {
  private bytesSinceYield = 0;
  private updating = false;

  private constructor(private readonly hash: Sha256) {}

  static async create(): Promise<SectionHasher> {
    return new SectionHasher(await createSha256());
  }

  /**
   * Hashes `bytes` after the bytes passed to earlier calls, at most 1 MiB at a
   * time, yielding to the event loop after every `HASH_YIELD_INTERVAL` bytes.
   * Don't call it again until it has settled.
   */
  async update(bytes: Uint8Array): Promise<void> {
    if (this.updating) {
      throw new Error('Cannot call SectionHasher.update() while another update is in progress');
    }
    this.updating = true;
    try {
      for (let i = 0; i < bytes.length; i += SHA256_COPY_SIZE) {
        const piece = bytes.subarray(i, i + SHA256_COPY_SIZE);
        this.hash.update(piece);
        this.bytesSinceYield += piece.length;
        if (this.bytesSinceYield >= HASH_YIELD_INTERVAL) {
          this.bytesSinceYield = 0;
          await yieldToEventLoop();
        }
      }
    } finally {
      this.updating = false;
    }
  }

  /**
   * Returns the lowercase hex digest and frees the hash. The hasher can't be
   * used afterwards.
   */
  digestHex(): string {
    if (this.updating) {
      throw new Error('Cannot call SectionHasher.digestHex() while an update is in progress');
    }
    return this.hash.digestHex();
  }

  /** Frees the hash without computing the digest. */
  delete(): void {
    this.hash.delete();
  }
}
