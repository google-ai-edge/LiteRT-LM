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

import {getLitertlmHeaderPrefixSize, type LitertlmSection, parseLitertlmSections, readLitertlmHeaderEndOffset} from './model_cache_wasm.js';

/**
 * How a `.litertlm` file is laid out: the header region, then the sections,
 * with zero padding between them and after the last one.
 */
export declare interface ModelLayout {
  /**
   * The file's bytes before its first section: the header, and any padding
   * after it.
   */
  header: Uint8Array;
  /** The sections, sorted by offset. */
  sections: LitertlmSection[];
}

/**
 * The largest header region (the bytes before the first section) that
 * `readModelLayout` accepts. The header's size comes from the file, so this
 * keeps a malformed or malicious file from making us fetch or allocate an
 * arbitrary amount of memory. Real headers are a few KB.
 */
export const MAX_HEADER_SIZE = 64 * 1024 * 1024;

/**
 * Reads the layout of a `.litertlm` file from its start.
 *
 * @param readPrefix Returns at least the first `size` bytes of the file. It's
 *     called with increasing sizes: first the module's header prefix size
 *     (`getLitertlmHeaderPrefixSize()`), then the header's size, then the size
 *     of the bytes before the first section, but only when the bytes it
 *     returned before aren't enough.
 * @param fileSize The file's size, if known, to check the sections against.
 * @throws If the file isn't a valid `.litertlm` file, has no sections, has a
 *     header region larger than `MAX_HEADER_SIZE` (or than the file), or has a
 *     section that ends after `fileSize`.
 */
export async function readModelLayout(
  readPrefix: (size: number) => Promise<Uint8Array>,
  fileSize?: number,
): Promise<ModelLayout> {
  if (
    fileSize !== undefined &&
    (!Number.isSafeInteger(fileSize) || fileSize < 0)
  ) {
    throw new RangeError(
      `File size must be a non-negative safe integer, got ${fileSize}`,
    );
  }
  let prefix = await readPrefix(await getLitertlmHeaderPrefixSize());
  const headerEnd = await readLitertlmHeaderEndOffset(prefix);
  checkHeaderSize(headerEnd, fileSize);
  if (prefix.length < headerEnd) {
    prefix = await readPrefix(headerEnd);
  }
  const sections = await parseLitertlmSections(prefix.subarray(0, headerEnd));
  if (sections.length === 0) {
    throw new Error('The .litertlm file has no sections');
  }
  sections.sort(
    (a, b) => a.beginOffset - b.beginOffset || a.endOffset - b.endOffset,
  );
  const last = sections[sections.length - 1];
  if (fileSize !== undefined && last.endOffset > fileSize) {
    throw new Error(
      `Section ${last.index} of the .litertlm file ends at ` +
        `${last.endOffset}, after the end of the ${fileSize} byte file`,
    );
  }
  const headerSize = sections[0].beginOffset;
  checkHeaderSize(headerSize, fileSize);
  if (prefix.length < headerSize) {
    const parsedHeader = prefix.slice(0, headerEnd);
    prefix = await readPrefix(headerSize);
    if (prefix.length < headerSize) {
      throw new Error(
        `The .litertlm file ended after ${prefix.length} bytes, before the ` +
          `first section at byte ${headerSize}`,
      );
    }
    for (let i = 0; i < parsedHeader.length; i++) {
      if (prefix[i] !== parsedHeader[i]) {
        throw new Error(
          'The .litertlm file header changed between reads',
        );
      }
    }
  }
  return {header: prefix.slice(0, headerSize), sections};
}

function checkHeaderSize(size: number, fileSize?: number) {
  if (size > MAX_HEADER_SIZE || (fileSize !== undefined && size > fileSize)) {
    throw new Error(
      `The .litertlm file's header region is too large: ${size} bytes`,
    );
  }
}

/** Returns whether every byte of `bytes` is zero. */
export function isAllZero(bytes: Uint8Array): boolean {
  for (let i = 0; i < bytes.length; i++) {
    if (bytes[i] !== 0) return false;
  }
  return true;
}
