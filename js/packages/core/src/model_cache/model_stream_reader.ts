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

import {type ByteRangeStreamOptions, ByteStreamReader} from './byte_stream_reader.js';
import {type LitertlmSection} from './model_cache_wasm.js';
import {isAllZero, readModelLayout} from './model_layout.js';

/**
 * Splits a `.litertlm` model `ReadableStream` into its header and consecutive
 * sections, verifying that all padding between and after sections is zero.
 *
 * Callers inspect `header` and `sections` after `open()`, then consume every
 * section in order with `skipNextSection()` or `streamNextSection()`, and
 * finally call `finish()` to verify any trailing padding and obtain the total
 * byte length.
 *
 * Built on `ByteStreamReader` so section streams pull on demand without
 * copying (compatible with `teeStream()` branches). Do not call the next
 * method until any stream returned by `streamNextSection()` has finished.
 */
export class ModelStreamReader {
  private nextSectionIndex = 0;
  private position: number;
  private advancing = false;

  private constructor(
    private readonly reader: ByteStreamReader,
    /** Bytes before the first section (the header and any padding after it). */
    readonly header: Uint8Array,
    /** The sections in the file, sorted by offset. */
    readonly sections: readonly LitertlmSection[],
    private readonly expectedSize: number | undefined,
  ) {
    this.position = header.length;
  }

  /**
   * Opens `source`, reading and validating the `.litertlm` header region.
   *
   * @param source Stream of the entire `.litertlm` file.
   * @param expectedSize Total file size, if known, to validate header and
   *     section offsets against.
   */
  static async open(
    source: ReadableStream<Uint8Array>,
    expectedSize?: number,
  ): Promise<ModelStreamReader> {
    const reader = new ByteStreamReader(source);
    let prefix = new Uint8Array(0);
    try {
      const {header, sections} = await readModelLayout(async (size) => {
        if (prefix.length < size) {
          const more = await reader.read(size - prefix.length);
          const bytes = new Uint8Array(size);
          bytes.set(prefix);
          bytes.set(more, prefix.length);
          prefix = bytes;
        }
        return prefix;
      }, expectedSize);
      return new ModelStreamReader(reader, header, sections, expectedSize);
    } catch (e) {
      await reader.cancel(e).catch(() => {});
      throw e;
    }
  }

  /**
   * Verifies any zero padding before the next section and discards the
   * section's bytes (e.g. when the section is already cached).
   */
  async skipNextSection(): Promise<void> {
    this.assertPositionSynced();
    this.advancing = true;
    try {
      const section = await this.advanceToNextSection();
      const skipping = this.reader.forEach(
        section.endOffset - section.beginOffset,
        () => {},
      );
      this.nextSectionIndex++;
      this.position = section.endOffset;
      await skipping;
    } finally {
      this.advancing = false;
    }
  }

  /**
   * Verifies any zero padding before the next section and returns a stream of
   * that section's bytes. The returned stream must be fully consumed before
   * calling another read method on this reader.
   */
  async streamNextSection(
    options?: ByteRangeStreamOptions,
  ): Promise<ReadableStream<Uint8Array>> {
    this.assertPositionSynced();
    this.advancing = true;
    try {
      const section = await this.advanceToNextSection();
      const stream = this.reader.stream(
        section.endOffset - section.beginOffset,
        options,
      );
      this.nextSectionIndex++;
      this.position = section.endOffset;
      return stream;
    } finally {
      this.advancing = false;
    }
  }

  /**
   * Reads and verifies any trailing zero padding after the last section,
   * returning the total number of bytes in the stream.
   */
  async finish(): Promise<number> {
    this.assertPositionSynced();
    if (this.nextSectionIndex !== this.sections.length) {
      throw new Error(
        `Cannot finish model stream: ${
          this.sections.length - this.nextSectionIndex
        } section(s) remaining`,
      );
    }
    this.advancing = true;
    try {
      let trailing = 0;
      await this.reader.forEachToEnd((piece) => {
        checkPadding(piece);
        trailing += piece.length;
        if (
          this.expectedSize !== undefined &&
          this.position + trailing > this.expectedSize
        ) {
          throw new Error(
            `The model stream exceeded its expected size of ${this.expectedSize} bytes`,
          );
        }
      });
      this.position += trailing;
      if (
        this.expectedSize !== undefined &&
        this.position !== this.expectedSize
      ) {
        throw new Error(
          `The model stream ended after ${this.position} bytes, expected ${this.expectedSize}`,
        );
      }
      return this.position;
    } finally {
      this.advancing = false;
    }
  }

  /** Cancels the underlying stream. */
  async cancel(reason?: unknown): Promise<void> {
    await this.reader.cancel(reason);
  }

  private async advanceToNextSection(): Promise<LitertlmSection> {
    if (this.nextSectionIndex >= this.sections.length) {
      throw new Error('All sections of the model stream have been read');
    }
    const section = this.sections[this.nextSectionIndex];
    const paddingSize = section.beginOffset - this.position;
    if (paddingSize > 0) {
      await this.reader.forEach(paddingSize, checkPadding);
    }
    return section;
  }

  private assertPositionSynced(): void {
    if (
      this.advancing ||
      this.reader.isBusy ||
      this.reader.position !== this.position
    ) {
      throw new Error(
        `ModelStreamReader is out of sync: expected position ${this.position}, ` +
          `got ${this.reader.position}. Finish consuming the previous section stream first.`,
      );
    }
  }
}

/** Throws if `piece`, from padding outside sections, contains non-zero bytes. */
function checkPadding(piece: Uint8Array): void {
  if (!isAllZero(piece)) {
    throw new Error('The model has data outside its sections');
  }
}
