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

// Helpers for model cache tests.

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
export function concat(chunks: Uint8Array[]): Uint8Array {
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
}

/**
 * Builds a minimal valid `.litertlm` file with the given sections listed in
 * the header in the exact order given.
 */
export function buildTestLitertlm(
  sections: readonly TestLitertlmSection[],
  totalSize?: number,
): Uint8Array<ArrayBuffer> {
  const n = sections.length;
  const firstTable = Math.ceil((60 + 4 * n) / 8) * 8;
  const fbSize = firstTable + 24 * n;
  const headerEnd = 32 + fbSize;
  const minSize = sections.reduce(
    (max, s) => Math.max(max, s.end),
    headerEnd,
  );
  const bytes = new Uint8Array(totalSize ?? minSize);
  const view = new DataView(bytes.buffer);

  // Prefix: magic "LITERTLM", version 1.0.0, padding, uint64 headerEnd.
  bytes.set(new TextEncoder().encode('LITERTLM'), 0);
  view.setUint32(8, 1, /* littleEndian= */ true);
  view.setUint32(24, headerEnd, /* littleEndian= */ true);

  // FlatBuffer LiteRTLMMetaData starting at offset 32.
  const fb = 32;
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
  for (let i = 0; i < n; i++) {
    const table = firstTable + 24 * i;
    u32(60 + 4 * i, table - (60 + 4 * i));
    i32(table, table - 40);
    u64(table + 8, sections[i].begin);
    u64(table + 16, sections[i].end);
    if (sections[i].data) {
      bytes.set(sections[i].data!, sections[i].begin);
    }
  }
  return bytes;
}
