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

import {ModelSource} from './model_source.js';

/** Options for `ModelCache.put()`. */
export declare interface ModelCachePutOptions {
  /** Aborts the write. The model isn't stored if it's aborted. */
  signal?: AbortSignal;
  /**
   * Whether to request persistent storage after the write succeeds.
   * Overrides the cache's own setting if set.
   */
  persistentStorage?: boolean;
}

/** Information about a model stored in a cache. */
export declare interface CachedModelInfo {
  /** The model's cache key (see `ModelSource.cacheKey`). */
  key: string;
  /** The URL the model was downloaded from, if known. */
  url?: string;
  sha256?: string;
  size: number;
  storedAt?: Date;
  hfRepo?: string;
  hfPath?: string;
  hfRevision?: string;
}

/**
 * Stores downloaded models.
 *
 * `get()` and `put()` don't take the model's lock or wait for each other.
 * Since a model only becomes visible once `put()` has stored all of it, a
 * `get()` during a `put()` of the same model sees the previous entry (or a
 * miss), never a partial one.
 *
 * Callers coordinate access across tabs and workers with the Web Lock named
 * `getModelLockName(getCacheKey(source))`. The model loader does this:
 *
 * - It holds the lock shared while reading the `Blob` returned by `get()`,
 *   since deleting the model may make that `Blob` unreadable.
 * - It holds the lock exclusively while downloading a model and storing it
 *   with `put()`, so that other tabs wait for the download instead of
 *   repeating it, and check the cache again afterwards.
 *
 * Implementations must not take that lock in `get()` or `put()`, since the
 * caller may already hold it and Web Locks aren't reentrant. `delete()` and
 * `clear()` should take it exclusively, so that they wait for reads of each
 * model to finish.
 */
export declare interface ModelCache {
  readonly name: string;
  /**
   * Returns the cached model, or undefined if it isn't cached. Never throws
   * for a miss. The `Blob` may become unreadable if the model is deleted, so
   * read it while holding the model's lock shared.
   */
  get(source: ModelSource): Promise<Blob | undefined>;
  /**
   * Returns the cached `.litertlm` sections with these SHA-256s, whichever
   * models they were stored with. Sections that aren't cached are left out.
   * Like `get()`, the `Blob`s may become unreadable if their models are
   * deleted.
   */
  getSections?(sha256s: readonly string[]): Promise<Map<string, Blob>>;
  /**
   * Stores a model. The model only becomes visible once it has been written
   * completely.
   *
   * `data` is always either consumed or cancelled, even if this fails.
   *
   * @throws A `QuotaExceededError` `DOMException`, before reading more than
   *     the model's header, if there isn't enough storage for the model.
   */
  put(
    source: ModelSource,
    data: ReadableStream<Uint8Array> | Blob,
    options?: ModelCachePutOptions,
  ): Promise<void>;
  /** Lists the cached models. */
  list?(): Promise<CachedModelInfo[]>;
  /**
   * Deletes a cached model, given its source or cache key. Returns whether it
   * was cached. Waits for reads of the model to finish (see above).
   */
  delete?(source: ModelSource | string): Promise<boolean>;
  /**
   * Deletes all cached models and any unreferenced or partial sections. Waits
   * for reads of each cached model and writes in progress to finish.
   */
  clear?(): Promise<void>;
}

/** A `ModelCache` that supports listing, deleting, and clearing models. */
export type ManagedModelCache = ModelCache &
  Required<Pick<ModelCache, 'list' | 'delete' | 'clear'>>;
