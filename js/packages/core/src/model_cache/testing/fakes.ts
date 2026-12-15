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

// Fakes of the web platform APIs used by the model cache, for tests. Install
// them with `setCacheEnvironmentForTesting()`.

import {CacheLike, CacheStorageLike, LockManagerLike, StorageBucketLike, StorageBucketManagerLike, StorageBucketOpenOptions, StorageManagerLike} from '../environment.js';

declare interface FakeCacheEntry {
  body: Uint8Array<ArrayBuffer>;
  headers: Headers;
}

/**
 * A fake `Cache`. Like the real one, `put()` only stores an entry once its
 * whole body has been read, and stores nothing if reading it fails.
 */
export class FakeCache implements CacheLike {
  readonly entries = new Map<string, FakeCacheEntry>();
  /** Called before reading each chunk of a body being put, if set. */
  beforePutChunk?: () => Promise<void>;
  /** Number of bytes read by `put()` calls so far. */
  bytesRead = 0;

  async match(request: string): Promise<Response|undefined> {
    const entry = this.entries.get(request);
    return entry && new Response(entry.body, {headers: entry.headers});
  }

  async put(request: string, response: Response): Promise<void> {
    const chunks: Uint8Array[] = [];
    if (response.body) {
      const reader = response.body.getReader();
      while (true) {
        await this.beforePutChunk?.();
        const {done, value} = await reader.read();
        if (done) break;
        // Copy, since the chunk may be reused after the next read.
        chunks.push(value.slice());
        this.bytesRead += value.byteLength;
      }
    }
    this.entries.set(
        request, {body: concat(chunks), headers: new Headers(response.headers)});
  }

  async delete(request: string): Promise<boolean> {
    return this.entries.delete(request);
  }

  async keys(): Promise<readonly Request[]> {
    return [...this.entries.keys()].map(url => new Request(url));
  }
}

/** A fake `CacheStorage`. */
export class FakeCacheStorage implements CacheStorageLike {
  readonly caches = new Map<string, FakeCache>();

  async open(cacheName: string): Promise<FakeCache> {
    let cache = this.caches.get(cacheName);
    if (!cache) {
      cache = new FakeCache();
      this.caches.set(cacheName, cache);
    }
    return cache;
  }
}

/** A fake Storage Bucket. */
export class FakeStorageBucket implements StorageBucketLike {
  readonly caches = new FakeCacheStorage();
  persistCalls = 0;

  async persist(): Promise<boolean> {
    this.persistCalls++;
    return true;
  }
}

/** A fake `navigator.storageBuckets`. */
export class FakeStorageBucketManager implements StorageBucketManagerLike {
  readonly buckets = new Map<string, FakeStorageBucket>();
  readonly openCalls: Array<{name: string, options?: StorageBucketOpenOptions}> =
      [];

  async open(name: string, options?: StorageBucketOpenOptions):
      Promise<FakeStorageBucket> {
    this.openCalls.push({name, options});
    let bucket = this.buckets.get(name);
    if (!bucket) {
      bucket = new FakeStorageBucket();
      this.buckets.set(name, bucket);
    }
    return bucket;
  }
}

/** A fake `navigator.storage`. */
export class FakeStorageManager implements StorageManagerLike {
  persistCalls = 0;

  constructor(public quota = 1e12, public usage = 0) {}

  async estimate(): Promise<StorageEstimate> {
    return {quota: this.quota, usage: this.usage};
  }

  async persist(): Promise<boolean> {
    this.persistCalls++;
    return true;
  }
}

declare interface PendingLockRequest {
  name: string;
  mode: LockMode;
  grant: () => void;
}

/** A fake `navigator.locks` with shared and exclusive locks. */
export class FakeLockManager implements LockManagerLike {
  /** Every request, in order. */
  readonly requests: Array<{name: string, mode: LockMode}> = [];
  private readonly held = new Map<string, {mode: LockMode, count: number}>();
  private readonly pending: PendingLockRequest[] = [];

  request(
      name: string, options: LockOptions,
      callback: (lock: Lock|null) => Promise<void>): Promise<void> {
    const mode = options.mode ?? 'exclusive';
    const signal = options.signal;
    this.requests.push({name, mode});
    if (options.ifAvailable) {
      const held = this.held.get(name);
      const busy =
          (held && (held.mode === 'exclusive' || mode === 'exclusive')) ||
          this.pending.some(p => p.name === name);
      if (busy) {
        return callback(null);
      }
    }
    return new Promise<void>((resolve, reject) => {
      if (signal?.aborted) {
        reject(signal.reason);
        return;
      }
      const request: PendingLockRequest = {
        name,
        mode,
        grant: () => {
          signal?.removeEventListener('abort', onAbort);
          const lock: Lock = {name, mode};
          callback(lock).then(resolve, reject).finally(() => {
            this.release(name);
          });
        },
      };
      const onAbort = () => {
        const index = this.pending.indexOf(request);
        if (index >= 0) {
          this.pending.splice(index, 1);
          reject(signal!.reason);
        }
      };
      signal?.addEventListener('abort', onAbort);
      this.pending.push(request);
      this.grantPending();
    });
  }

  /** Returns the mode a lock is held in, or undefined if it isn't held. */
  heldMode(name: string): LockMode|undefined {
    return this.held.get(name)?.mode;
  }

  private release(name: string): void {
    const held = this.held.get(name)!;
    if (--held.count === 0) {
      this.held.delete(name);
    }
    this.grantPending();
  }

  private grantPending(): void {
    const blocked = new Set<string>();
    for (const request of [...this.pending]) {
      if (blocked.has(request.name)) continue;
      const held = this.held.get(request.name);
      if (held && (held.mode === 'exclusive' || request.mode === 'exclusive')) {
        // Requests are granted in order, so later ones for the same name wait.
        blocked.add(request.name);
        continue;
      }
      this.pending.splice(this.pending.indexOf(request), 1);
      if (held) {
        held.count++;
      } else {
        this.held.set(request.name, {mode: request.mode, count: 1});
      }
      request.grant();
    }
  }
}

/** A stream source whose chunks are pushed by the test. */
export class ControlledSource {
  readonly stream: ReadableStream<Uint8Array>;
  /** Number of chunks the stream has been asked for. */
  pulls = 0;
  cancelled = false;
  cancelReason: unknown;
  private controller!: ReadableStreamDefaultController<Uint8Array>;

  constructor() {
    this.stream = new ReadableStream<Uint8Array>(
        {
          start: controller => {
            this.controller = controller;
          },
          pull: () => {
            this.pulls++;
          },
          cancel: reason => {
            this.cancelled = true;
            this.cancelReason = reason;
          },
        },
        {highWaterMark: 0});
  }

  enqueue(chunk: Uint8Array): void {
    this.controller.enqueue(chunk);
  }

  close(): void {
    this.controller.close();
  }

  error(reason: unknown): void {
    this.controller.error(reason);
  }
}

/** Returns a stream of `data` in chunks of `chunkSize` bytes. */
export function streamOf(
    data: Uint8Array, chunkSize = 4): ReadableStream<Uint8Array> {
  let position = 0;
  return new ReadableStream<Uint8Array>({
    pull(controller) {
      if (position >= data.length) {
        controller.close();
        return;
      }
      controller.enqueue(data.slice(position, position + chunkSize));
      position += chunkSize;
    },
  });
}

/** Reads a whole stream. */
export async function readAll(stream: ReadableStream<Uint8Array>):
    Promise<Uint8Array> {
  const chunks: Uint8Array[] = [];
  const reader = stream.getReader();
  while (true) {
    const {done, value} = await reader.read();
    if (done) break;
    chunks.push(value.slice());
  }
  return concat(chunks);
}

/** Concatenates byte arrays. */
export function concat(chunks: Uint8Array[]): Uint8Array<ArrayBuffer> {
  const result =
      new Uint8Array(chunks.reduce((sum, chunk) => sum + chunk.length, 0));
  let offset = 0;
  for (const chunk of chunks) {
    result.set(chunk, offset);
    offset += chunk.length;
  }
  return result;
}

/** Returns `size` bytes of test data. */
export function testData(size: number): Uint8Array<ArrayBuffer> {
  return Uint8Array.from({length: size}, (unused, i) => (i * 7 + 3) % 256);
}

/** Waits for pending promise callbacks and stream operations to run. */
export function flush(): Promise<void> {
  return new Promise(resolve => {
    setTimeout(resolve, 0);
  });
}

/** A section to include in a synthetic `.litertlm` file built for tests. */
export declare interface TestLitertlmSection {
  begin: number;
  end: number;
  data?: Uint8Array;
  sha256?: string;
}

/**
 * Builds a minimal valid `.litertlm` file with the given sections listed in
 * the header in the exact order given.
 */
export function buildTestLitertlm(
  sections: readonly TestLitertlmSection[],
  totalSize?: number,
): Uint8Array<ArrayBuffer> {
  const encoder = new TextEncoder();
  const n = sections.length;
  const firstTable = Math.ceil((60 + 4 * n) / 8) * 8;
  const afterTables = firstTable + 24 * n;
  const shaBytes = sections.map((s) =>
    s.sha256 === undefined ? undefined : encoder.encode(s.sha256),
  );
  const hasHashes = shaBytes.some((b) => b !== undefined);
  let fbSize = afterTables;
  if (hasHashes) {
    fbSize += 44; // shared vtables (12 + 12 + 8) + "sha256" string (12)
    for (const b of shaBytes) {
      if (b !== undefined) {
        fbSize += 32 + Math.ceil((4 + b.length + 1) / 4) * 4;
      }
    }
  }
  const headerEnd = 32 + fbSize;
  const minSize = sections.reduce(
    (max, s) => Math.max(max, s.end),
    headerEnd,
  );
  const bytes = new Uint8Array(totalSize ?? minSize);
  const view = new DataView(bytes.buffer);

  // Prefix: magic "LITERTLM", version 1.0.0, padding, uint64 headerEnd.
  bytes.set(encoder.encode('LITERTLM'), 0);
  view.setUint32(8, 1, /* littleEndian= */ true);
  view.setUint32(24, headerEnd, /* littleEndian= */ true);

  // FlatBuffer LiteRTLMMetaData starting at offset 32.
  const fb = 32;
  const u8 = (off: number, v: number) => view.setUint8(fb + off, v);
  const u16 = (off: number, v: number) => view.setUint16(fb + off, v, true);
  const u32 = (off: number, v: number) => view.setUint32(fb + off, v, true);
  const i32 = (off: number, v: number) => view.setInt32(fb + off, v, true);
  const u64 = (off: number, v: number) => {
    view.setUint32(fb + off, v >>> 0, true);
    view.setUint32(fb + off + 4, Math.floor(v / 0x100000000), true);
  };

  u32(0, 16); // root -> LiteRTLMMetaData table at 16
  // LiteRTLMMetaData vtable at 4: size=8, table=8, f0=0, f1=4 (section_metadata)
  u16(4, 8);
  u16(6, 8);
  u16(10, 4);
  // LiteRTLMMetaData table at 16
  i32(16, 16 - 4);
  u32(20, 32 - 20); // -> SectionMetadata table at 32
  // SectionMetadata vtable at 24: size=6, table=8, f0=4 (objects)
  u16(24, 6);
  u16(26, 8);
  u16(28, 4);
  // SectionMetadata table at 32
  i32(32, 32 - 24);
  u32(36, 56 - 36); // -> objects vector at 56
  // SectionObject shared vtable at 40: size=10, table=24, f0=0, f1=8, f2=16
  u16(40, 10);
  u16(42, 24);
  u16(46, 8);
  u16(48, 16);
  // objects vector at 56
  u32(56, n);

  const secWithItemsVtable = afterTables;
  const kvpVtable = afterTables + 12;
  const strValVtable = afterTables + 24;
  // FlatBuffer uoffsets must point forward, so place the shared key string at
  // the end after all KeyValuePair tables.
  const keyStr = fbSize - 12;
  let cursor = afterTables + 32;
  if (hasHashes) {
    // SectionObject vtable with f0(items)=4, f1(begin)=8, f2(end)=16.
    u16(secWithItemsVtable, 10);
    u16(secWithItemsVtable + 2, 24);
    u16(secWithItemsVtable + 4, 4);
    u16(secWithItemsVtable + 6, 8);
    u16(secWithItemsVtable + 8, 16);
    // KeyValuePair vtable: f0(key)=4, f1(value_type)=8, f2(value)=12.
    u16(kvpVtable, 10);
    u16(kvpVtable + 2, 16);
    u16(kvpVtable + 4, 4);
    u16(kvpVtable + 6, 8);
    u16(kvpVtable + 8, 12);
    // StringValue vtable: f0(value)=4.
    u16(strValVtable, 6);
    u16(strValVtable + 2, 8);
    u16(strValVtable + 4, 4);
    // "sha256" key string.
    const keyBytes = encoder.encode('sha256');
    u32(keyStr, keyBytes.length);
    bytes.set(keyBytes, fb + keyStr + 4);
  }

  for (let i = 0; i < n; i++) {
    const table = firstTable + 24 * i;
    u32(60 + 4 * i, table - (60 + 4 * i));
    const hash = shaBytes[i];
    if (hash !== undefined) {
      const itemsVec = cursor;
      const kvp = cursor + 8;
      const strVal = cursor + 24;
      const valStr = cursor + 32;
      cursor = valStr + Math.ceil((4 + hash.length + 1) / 4) * 4;
      i32(table, table - secWithItemsVtable);
      u32(table + 4, itemsVec - (table + 4));
      u32(itemsVec, 1);
      u32(itemsVec + 4, kvp - (itemsVec + 4));
      i32(kvp, kvp - kvpVtable);
      u32(kvp + 4, keyStr - (kvp + 4));
      u8(kvp + 8, 9); // VData.StringValue
      u32(kvp + 12, strVal - (kvp + 12));
      i32(strVal, strVal - strValVtable);
      u32(strVal + 4, valStr - (strVal + 4));
      u32(valStr, hash.length);
      bytes.set(hash, fb + valStr + 4);
    } else {
      i32(table, table - 40);
    }
    u64(table + 8, sections[i].begin);
    u64(table + 16, sections[i].end);
    if (sections[i].data) {
      bytes.set(sections[i].data!, sections[i].begin);
    }
  }
  return bytes;
}
