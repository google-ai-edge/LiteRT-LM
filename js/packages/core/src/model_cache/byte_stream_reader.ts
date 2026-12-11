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

/** Options for `ByteStreamReader.stream()`. */
export declare interface ByteRangeStreamOptions {
  /**
   * Called with each piece before it's passed on. The stream fails if it
   * throws.
   */
  onPiece?: (piece: Uint8Array) => void | Promise<void>;
  /**
   * Called after the last piece, before the stream closes. The stream fails
   * instead of closing if it throws, e.g. if a hash doesn't match.
   */
  beforeClose?: () => void | Promise<void>;
}

/**
 * Low-level byte-range cursor over a `ReadableStream`, used by
 * `ModelStreamReader` to split a `.litertlm` stream into its header, padding,
 * and section streams.
 *
 * Pieces passed to callbacks or streams are views of the source's chunks
 * without copying, and are only valid until the next read from the source.
 * The source is only read when the current range's consumer asks for more, so
 * a consumer must be done with a range before the next one is read.
 */
export class ByteStreamReader {
  private readonly reader: ReadableStreamDefaultReader<Uint8Array>;
  private leftover: Uint8Array = new Uint8Array(0);
  private consumed = 0;
  private cancelled = false;
  private reading = false;
  private streaming = false;

  constructor(source: ReadableStream<Uint8Array>) {
    this.reader = source.getReader();
  }

  /** Number of bytes read so far. */
  get position(): number {
    return this.consumed;
  }

  /** Whether a read or a range stream from `stream()` is still in progress. */
  get isBusy(): boolean {
    return this.reading || this.streaming;
  }

  /** Returns a copy of the next `size` bytes. */
  async read(size: number): Promise<Uint8Array<ArrayBuffer>> {
    this.assertNotCancelled();
    this.assertNotBusy();
    assertValidSize(size);
    const result = new Uint8Array(size);
    let offset = 0;
    await this.forEach(size, (piece) => {
      result.set(piece, offset);
      offset += piece.length;
    });
    return result;
  }

  /**
   * Passes the next `size` bytes to `onPiece`, in pieces, waiting for each
   * call to settle.
   *
   * @throws If the source ends first, or if `onPiece` throws.
   */
  async forEach(
    size: number,
    onPiece: (piece: Uint8Array) => void | Promise<void>,
  ): Promise<void> {
    this.assertNotCancelled();
    this.assertNotBusy();
    assertValidSize(size);
    this.reading = true;
    try {
      let remaining = size;
      while (remaining > 0) {
        const piece = await this.nextPiece(remaining);
        remaining -= piece.length;
        await onPiece(piece);
        this.assertNotCancelled();
      }
    } finally {
      this.reading = false;
    }
  }

  /**
   * Passes the rest of the source to `onPiece`, in pieces, waiting for each
   * call to settle. Returns the number of bytes passed.
   */
  async forEachToEnd(
    onPiece: (piece: Uint8Array) => void | Promise<void>,
  ): Promise<number> {
    this.assertNotCancelled();
    this.assertNotBusy();
    this.reading = true;
    try {
      let size = 0;
      while (true) {
        const piece = await this.nextPieceOrEnd(Infinity);
        if (!piece) {
          this.assertNotCancelled();
          return size;
        }
        size += piece.length;
        await onPiece(piece);
      }
    } finally {
      this.reading = false;
    }
  }

  /**
   * Returns a stream of the next `size` bytes. Pieces are read from the
   * source as the stream's consumer asks for them, so don't read from this
   * reader until the consumer is done.
   */
  stream(
    size: number,
    options: ByteRangeStreamOptions = {},
  ): ReadableStream<Uint8Array> {
    this.assertNotCancelled();
    this.assertNotBusy();
    assertValidSize(size);
    this.streaming = true;
    let remaining = size;
    return new ReadableStream<Uint8Array>(
      {
        pull: async (controller) => {
          let piece: Uint8Array | undefined;
          if (remaining > 0) {
            piece = await this.nextPiece(remaining);
            remaining -= piece.length;
            await options.onPiece?.(piece);
          }
          this.assertNotCancelled();
          if (remaining === 0) {
            await options.beforeClose?.();
            this.assertNotCancelled();
            this.streaming = false;
            if (piece) controller.enqueue(piece);
            controller.close();
          } else if (piece) {
            controller.enqueue(piece);
          }
        },
      },
      // Read from the source only when the consumer asks. See the class
      // comment.
      {highWaterMark: 0},
    );
  }

  /** Cancels the source. */
  async cancel(reason?: unknown): Promise<void> {
    this.cancelled = true;
    this.leftover = new Uint8Array(0);
    await this.reader.cancel(reason);
  }

  private assertNotCancelled(): void {
    if (this.cancelled) {
      throw new Error('The byte stream reader was cancelled');
    }
  }

  private assertNotBusy(): void {
    if (this.reading || this.streaming) {
      throw new Error(
        'Cannot read from ByteStreamReader while another read or range stream is unfinished',
      );
    }
  }

  /**
   * Returns the next piece of at most `maxSize` bytes.
   *
   * @throws If the source has ended.
   */
  private async nextPiece(maxSize: number): Promise<Uint8Array> {
    const piece = await this.nextPieceOrEnd(maxSize);
    if (!piece) {
      throw new Error(
        `The stream ended after ${this.consumed} bytes, before the end of ` +
          'the expected data',
      );
    }
    return piece;
  }

  /**
   * Returns the next piece of at most `maxSize` bytes, or undefined if the
   * source has ended.
   */
  private async nextPieceOrEnd(
    maxSize: number,
  ): Promise<Uint8Array | undefined> {
    this.assertNotCancelled();
    while (this.leftover.length === 0) {
      const {done, value} = await this.reader.read();
      this.assertNotCancelled();
      if (done) return undefined;
      this.leftover = value;
    }
    const piece = this.leftover.subarray(0, maxSize);
    this.leftover = this.leftover.subarray(piece.length);
    this.consumed += piece.length;
    return piece;
  }
}

function assertValidSize(size: number): void {
  if (!Number.isSafeInteger(size) || size < 0) {
    throw new RangeError(
      `Byte range size must be a non-negative safe integer, got ${size}`,
    );
  }
}
