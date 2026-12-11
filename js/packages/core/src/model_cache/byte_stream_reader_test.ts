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

import {ByteStreamReader} from './byte_stream_reader.js';
import {ControlledSource, readAll, streamOf, testData} from './testing/fakes.js';

describe('ByteStreamReader', () => {
  it('reads consecutive ranges across chunk boundaries', async () => {
    const data = testData(20);
    const reader = new ByteStreamReader(streamOf(data, 3));

    expect(await reader.read(5)).toEqual(data.subarray(0, 5));
    expect(reader.position).toBe(5);
    const pieces: Uint8Array[] = [];
    await reader.forEach(7, (piece) => {
      pieces.push(piece.slice());
    });
    // The rest of the second chunk, then two more chunks.
    expect(pieces).toEqual([
      data.subarray(5, 6),
      data.subarray(6, 9),
      data.subarray(9, 12),
    ]);
    expect(await readAll(reader.stream(4))).toEqual(data.subarray(12, 16));
    expect(await reader.forEachToEnd(() => {})).toBe(4);
    expect(reader.position).toBe(20);
  });

  it('streams a range with callbacks, reading only when asked', async () => {
    const source = new ControlledSource();
    const reader = new ByteStreamReader(source.stream);
    const seen: number[] = [];
    let closing = false;

    const stream = reader.stream(4, {
      onPiece: (piece) => {
        seen.push(...piece);
      },
      beforeClose: () => {
        closing = true;
      },
    });
    const streamReader = stream.getReader();
    expect(source.pulls).toBe(0);

    const firstRead = streamReader.read();
    source.enqueue(new Uint8Array([1, 2]));
    expect((await firstRead).value).toEqual(new Uint8Array([1, 2]));
    expect(closing).toBeFalse();
    const secondRead = streamReader.read();
    source.enqueue(new Uint8Array([3, 4, 5]));
    expect((await secondRead).value).toEqual(new Uint8Array([3, 4]));
    expect((await streamReader.read()).done).toBeTrue();
    expect(seen).toEqual([1, 2, 3, 4]);
    expect(closing).toBeTrue();
    // The rest of the chunk is left for the next range.
    expect(await reader.read(1)).toEqual(new Uint8Array([5]));
  });

  it('fails the stream if beforeClose throws', async () => {
    const reader = new ByteStreamReader(streamOf(testData(4)));

    const stream = reader.stream(4, {
      beforeClose: () => {
        throw new Error('hash mismatch');
      },
    });

    await expectAsync(readAll(stream)).toBeRejectedWithError('hash mismatch');
  });

  it('fails a fixed-length read if beforeClose throws', async () => {
    const reader = new ByteStreamReader(streamOf(testData(4), 2));
    const stream = reader.stream(4, {
      beforeClose: () => {
        throw new Error('hash mismatch');
      },
    });

    await expectAsync(
      new ByteStreamReader(stream).read(4),
    ).toBeRejectedWithError('hash mismatch');
  });

  it('runs beforeClose for a zero-byte range stream', async () => {
    const reader = new ByteStreamReader(streamOf(testData(4)));
    let closed = false;

    const bytes = await readAll(
      reader.stream(0, {
        beforeClose: () => {
          closed = true;
        },
      }),
    );

    expect(bytes.length).toBe(0);
    expect(closed).toBeTrue();
    expect(reader.position).toBe(0);
  });

  it('rejects negative, NaN, and non-integer sizes', async () => {
    const reader = new ByteStreamReader(streamOf(testData(4)));

    for (const badSize of [-1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
      await expectAsync(reader.read(badSize)).toBeRejectedWithError(RangeError);
      await expectAsync(
        reader.forEach(badSize, () => {}),
      ).toBeRejectedWithError(RangeError);
      expect(() => reader.stream(badSize)).toThrowError(RangeError);
    }
  });

  it('fails if the source ends early', async () => {
    const reader = new ByteStreamReader(streamOf(testData(4)));

    await expectAsync(reader.read(5)).toBeRejectedWithError(
      /stream ended after 4 bytes/,
    );
  });

  it('fails a range stream if the source ends early', async () => {
    const reader = new ByteStreamReader(streamOf(testData(4)));

    await expectAsync(readAll(reader.stream(5))).toBeRejectedWithError(
      /stream ended after 4 bytes/,
    );
  });

  it('cancels the source', async () => {
    const source = new ControlledSource();
    const reader = new ByteStreamReader(source.stream);

    await reader.cancel(new Error('stop'));

    expect(source.cancelled).toBeTrue();
  });

  it('fails reads and drops leftover bytes after cancel()', async () => {
    const source = new ControlledSource();
    const reader = new ByteStreamReader(source.stream);
    source.enqueue(new Uint8Array([1, 2, 3, 4, 5]));
    expect(await reader.read(2)).toEqual(new Uint8Array([1, 2]));

    await reader.cancel(new Error('stop'));

    let sawPiece = false;
    await expectAsync(
      reader.forEachToEnd(() => {
        sawPiece = true;
      }),
    ).toBeRejectedWithError(/cancelled/);
    expect(sawPiece).toBeFalse();
    await expectAsync(reader.read(0)).toBeRejectedWithError(/cancelled/);
    await expectAsync(
      reader.forEach(0, () => {}),
    ).toBeRejectedWithError(/cancelled/);
    expect(() => reader.stream(2)).toThrowError(/cancelled/);
  });

  it('fails a range stream if cancelled during async beforeClose', async () => {
    const reader = new ByteStreamReader(streamOf(testData(4)));
    let releaseBeforeClose!: () => void;
    const beforeCloseStarted = new Promise<void>((resolve) => {
      releaseBeforeClose = resolve;
    });
    let resumeBeforeClose!: () => void;

    const stream = reader.stream(4, {
      beforeClose: async () => {
        releaseBeforeClose();
        await new Promise<void>((resolve) => {
          resumeBeforeClose = resolve;
        });
      },
    });
    const reading = readAll(stream);
    await beforeCloseStarted;
    await reader.cancel(new Error('stop'));
    resumeBeforeClose();

    await expectAsync(reading).toBeRejectedWithError(/cancelled/);
  });

  it('fails a range stream immediately if cancelled during async onPiece', async () => {
    const reader = new ByteStreamReader(streamOf(testData(4), 2));
    let onPieceStarted!: () => void;
    const started = new Promise<void>((resolve) => {
      onPieceStarted = resolve;
    });
    let resumeOnPiece!: () => void;

    const stream = reader.stream(4, {
      onPiece: async () => {
        onPieceStarted();
        await new Promise<void>((resolve) => {
          resumeOnPiece = resolve;
        });
      },
    });
    const streamReader = stream.getReader();
    const firstRead = streamReader.read();
    await started;
    await reader.cancel(new Error('stop'));
    resumeOnPiece();

    await expectAsync(firstRead).toBeRejectedWithError(/cancelled/);
  });

  it('fails forEach() if cancelled during async onPiece on the final piece', async () => {
    const reader = new ByteStreamReader(streamOf(testData(4), 4));
    let onPieceStarted!: () => void;
    const started = new Promise<void>((resolve) => {
      onPieceStarted = resolve;
    });
    let resumeOnPiece!: () => void;

    const reading = reader.forEach(4, async () => {
      onPieceStarted();
      await new Promise<void>((resolve) => {
        resumeOnPiece = resolve;
      });
    });
    await started;
    await reader.cancel(new Error('stop'));
    resumeOnPiece();

    await expectAsync(reading).toBeRejectedWithError(/cancelled/);
  });

  it('rejects overlapping reads while an async read is in flight', async () => {
    const source = new ControlledSource();
    const reader = new ByteStreamReader(source.stream);

    const first = reader.read(2);

    await expectAsync(reader.read(1)).toBeRejectedWithError(/unfinished/);
    await expectAsync(
      reader.forEach(1, () => {}),
    ).toBeRejectedWithError(/unfinished/);
    await expectAsync(
      reader.forEachToEnd(() => {}),
    ).toBeRejectedWithError(/unfinished/);
    expect(() => reader.stream(1)).toThrowError(/unfinished/);

    source.enqueue(new Uint8Array([1, 2, 3]));
    expect(await first).toEqual(new Uint8Array([1, 2]));
    expect(await reader.read(1)).toEqual(new Uint8Array([3]));
  });

  it('rejects starting another read while a range stream is unfinished', async () => {
    const reader = new ByteStreamReader(streamOf(testData(10), 4));
    const rangeStream = reader.stream(4);

    await expectAsync(reader.read(1)).toBeRejectedWithError(/unfinished/);
    await expectAsync(
      reader.forEach(1, () => {}),
    ).toBeRejectedWithError(/unfinished/);
    await expectAsync(
      reader.forEachToEnd(() => {}),
    ).toBeRejectedWithError(/unfinished/);
    expect(() => reader.stream(1)).toThrowError(/unfinished/);

    // Finishing the range stream allows the next read.
    expect(await readAll(rangeStream)).toEqual(testData(10).subarray(0, 4));
    expect(await reader.read(2)).toEqual(testData(10).subarray(4, 6));

    // Cancelling a range stream early leaves the reader blocked.
    const cancelledStream = reader.stream(4);
    await cancelledStream.cancel();
    await expectAsync(reader.read(1)).toBeRejectedWithError(/unfinished/);
  });
});
