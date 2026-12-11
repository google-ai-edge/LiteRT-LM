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

// `.litertlm` section parsing and incremental SHA-256 for the model cache,
// backed by a small Wasm module that's separate from the LiteRT-LM engine
// (see cpp/model_cache_wasm.cc). The module is embedded in the JS, so this
// works anywhere, including service workers, without configuring a URL.

import {createModelCacheWasm, type ModelCacheWasmModule} from './cpp/model_cache_wasm.js';

/**
 * The most bytes copied into the Wasm heap at a time when hashing, so that
 * hashing a large chunk doesn't grow the heap by as much.
 */
export const SHA256_COPY_SIZE = 1 << 20;

/** A section of a `.litertlm` file, as listed in its header. */
export declare interface LitertlmSection {
  /** Index of the section in the header. */
  index: number;
  /** The section's `AnySectionDataType` value. */
  dataType: number;
  /** The section's "model_type" item, or an empty string. */
  modelType: string;
  /**
   * Lowercase hex SHA-256 of the section's bytes, from its header, or an
   * empty string if the header doesn't have one.
   */
  sha256: string;
  /** Offset of the section's first byte in the file. */
  beginOffset: number;
  /** Offset one past the section's last byte in the file. */
  endOffset: number;
}

/** An incremental SHA-256 hash. */
export declare interface Sha256 {
  /** Hashes `chunk` after the chunks passed to earlier calls. */
  update(chunk: Uint8Array): void;
  /**
   * Returns the lowercase hex digest of all the chunks and frees the hash's
   * Wasm memory. The hash can't be used afterwards.
   */
  digestHex(): string;
  /**
   * Frees the hash's Wasm memory without computing the digest. Does nothing if
   * it was already freed.
   */
  delete(): void;
}

let modulePromise: Promise<ModelCacheWasmModule> | undefined;

/**
 * Returns the model cache Wasm module, instantiating it on first use. Tries
 * again on the next call if instantiating it fails.
 */
export function loadModelCacheWasm(): Promise<ModelCacheWasmModule> {
  if (!modulePromise) {
    const promise = createModelCacheWasm();
    modulePromise = promise;
    promise.catch(() => {
      if (modulePromise === promise) modulePromise = undefined;
    });
  }
  return modulePromise;
}

/**
 * Returns how many bytes at the start of a `.litertlm` file
 * `readLitertlmHeaderEndOffset()` needs, from the module.
 */
export async function getLitertlmHeaderPrefixSize(): Promise<number> {
  return (await loadModelCacheWasm())._litertlm_header_prefix_size();
}

declare interface HeaderEndOffsetResult {
  headerEndOffset?: number;
  error?: string;
}

declare interface ParseSectionsResult {
  sections?: LitertlmSection[];
  error?: string;
}

/**
 * Reads the end offset of a `.litertlm` file's header, i.e. how many bytes
 * from the start of the file `parseLitertlmSections()` needs.
 *
 * @param prefix At least the first `getLitertlmHeaderPrefixSize()` bytes of
 *     the file. Extra bytes are ignored.
 * @throws If the prefix is too short or isn't from a `.litertlm` file.
 */
export async function readLitertlmHeaderEndOffset(
  prefix: Uint8Array,
): Promise<number> {
  const module = await loadModelCacheWasm();
  const result = callWithBytes(
    module,
    prefix.subarray(0, module._litertlm_header_prefix_size()),
    (data, length) => module._litertlm_read_header_end_offset(data, length),
  ) as HeaderEndOffsetResult;
  if (result.headerEndOffset === undefined) {
    throw new Error(`Invalid .litertlm header: ${result.error}`);
  }
  return result.headerEndOffset;
}

/**
 * Parses the sections listed in a `.litertlm` file's header.
 *
 * @param header The start of the file, up to at least the header's end
 *     offset (see `readLitertlmHeaderEndOffset()`). Extra bytes are ignored.
 * @return The sections, in header order.
 * @throws If the header is truncated or invalid, or if a section overlaps the
 *     header or another section or ends past `Number.MAX_SAFE_INTEGER`.
 */
export async function parseLitertlmSections(
  header: Uint8Array,
): Promise<LitertlmSection[]> {
  const module = await loadModelCacheWasm();
  const result = callWithBytes(module, header, (data, length) =>
    module._litertlm_parse_sections(data, length),
  ) as ParseSectionsResult;
  if (!result.sections) {
    throw new Error(`Invalid .litertlm header: ${result.error}`);
  }
  return result.sections;
}

/**
 * Creates an incremental SHA-256 hash. Call `digestHex()` or `delete()` when
 * done with it to free its Wasm memory.
 */
export async function createSha256(): Promise<Sha256> {
  return new WasmSha256(await loadModelCacheWasm());
}

/** Allocates `size` bytes in the heap, throwing if it's out of memory. */
function malloc(module: ModelCacheWasmModule, size: number): number {
  const pointer = module._malloc(size);
  if (pointer === 0) {
    throw outOfMemory(`allocating ${size} bytes`);
  }
  return pointer;
}

function outOfMemory(doing: string): Error {
  return new Error(`The model cache Wasm module ran out of memory ${doing}`);
}

/**
 * Copies `bytes` into the heap, calls `fn` with them, and returns the JSON
 * that `fn` returns, freeing both.
 */
function callWithBytes(
  module: ModelCacheWasmModule,
  bytes: Uint8Array,
  fn: (data: number, length: number) => number,
): unknown {
  // Allocate at least one byte so that the pointer is valid.
  const data = malloc(module, Math.max(bytes.length, 1));
  let resultPointer = 0;
  try {
    module.HEAPU8.set(bytes, data);
    resultPointer = fn(data, bytes.length);
    if (resultPointer === 0) {
      throw outOfMemory('returning a result');
    }
    return JSON.parse(module.UTF8ToString(resultPointer));
  } finally {
    module._free(data);
    if (resultPointer) module._free(resultPointer);
  }
}

class WasmSha256 implements Sha256 {
  private hasher: number;

  constructor(private readonly module: ModelCacheWasmModule) {
    this.hasher = module._litertlm_sha256_create();
    if (this.hasher === 0) {
      throw outOfMemory('creating a SHA-256 hash');
    }
  }

  update(chunk: Uint8Array): void {
    const hasher = this.getHasher();
    if (chunk.length === 0) return;
    const module = this.module;
    const bufferSize = Math.min(chunk.length, SHA256_COPY_SIZE);
    const buffer = malloc(module, bufferSize);
    try {
      for (let i = 0; i < chunk.length; i += bufferSize) {
        const piece = chunk.subarray(i, i + bufferSize);
        module.HEAPU8.set(piece, buffer);
        module._litertlm_sha256_update(hasher, buffer, piece.length);
      }
    } finally {
      module._free(buffer);
    }
  }

  digestHex(): string {
    const hasher = this.getHasher();
    const module = this.module;
    const out = malloc(module, 65);
    try {
      module._litertlm_sha256_finish(hasher, out);
      this.hasher = 0;
      return module.UTF8ToString(out);
    } finally {
      module._free(out);
    }
  }

  delete(): void {
    if (this.hasher) {
      this.module._litertlm_sha256_delete(this.hasher);
      this.hasher = 0;
    }
  }

  private getHasher(): number {
    if (!this.hasher) {
      throw new Error('This SHA-256 hash was already digested or deleted.');
    }
    return this.hasher;
  }
}
