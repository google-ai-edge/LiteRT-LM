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

// Types for the model cache's Wasm module, built from model_cache_wasm.cc.
// The implementation is generated (see BUILD).

/**
 * The model cache Wasm module. Pointers are offsets into `HEAPU8`, which is
 * replaced when the heap grows, so read it again after allocating.
 */
export declare interface ModelCacheWasmModule {
  readonly HEAPU8: Uint8Array;
  /** Returns 0 if it runs out of memory. */
  _malloc(size: number): number;
  _free(pointer: number): void;
  /** Reads a NUL-terminated UTF-8 string from the heap. */
  UTF8ToString(pointer: number): string;
  /**
   * Returns how many bytes at the start of a `.litertlm` file
   * `_litertlm_read_header_end_offset` needs.
   */
  _litertlm_header_prefix_size(): number;
  /**
   * Returns a `malloc`ed JSON string, `{"headerEndOffset": n}` or
   * `{"error": "..."}`, or 0 if the result can't be allocated (other
   * allocation failures abort).
   */
  _litertlm_read_header_end_offset(data: number, length: number): number;
  /**
   * Returns a `malloc`ed JSON string, `{"sections": [...]}` or
   * `{"error": "..."}`, or 0 if the result can't be allocated (other
   * allocation failures abort).
   */
  _litertlm_parse_sections(data: number, length: number): number;
  /** Returns a new SHA-256 hasher, or 0 if it can't be allocated. */
  _litertlm_sha256_create(): number;
  _litertlm_sha256_update(hasher: number, data: number, length: number): void;
  /**
   * Writes the hex digest and a NUL to `out` (65 bytes) and deletes the
   * hasher.
   */
  _litertlm_sha256_finish(hasher: number, out: number): void;
  _litertlm_sha256_delete(hasher: number): void;
}

/** Instantiates the model cache Wasm module. */
export declare function createModelCacheWasm(): Promise<ModelCacheWasmModule>;
