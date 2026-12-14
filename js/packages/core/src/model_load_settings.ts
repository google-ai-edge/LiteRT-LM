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

import {ModelCache, ModelLoadProgress} from './model_cache/index.js';

/** Settings for how an engine loads its model. */
export declare interface ModelLoadSettings {
  /**
   * Cache for models that are downloaded (given by URL, `hf://` URI, or
   * `ModelSource`), or false to not cache them. Without a cache, a model is
   * just downloaded: it isn't hashed, and no range requests are made.
   *
   * Defaults to `getDefaultModelCache()` from `@litert-lm/core/model-cache`,
   * which caches models with the Cache API in Chromium, one entry per
   * `.litertlm` section, and doesn't cache them in other browsers. Sections
   * are shared between models, and when a model isn't cached, only the
   * sections that aren't are downloaded.
   *
   * Models given as a `Blob` (including a `File`) or a `ReadableStream` are
   * never cached or hashed. Use `importModel()` from
   * `@litert-lm/core/model-cache` to cache one explicitly.
   */
  modelCache?: ModelCache|false;
  /**
   * Whether to request persistent storage after caching a model, so that the
   * browser doesn't evict it under storage pressure. Defaults to the cache's
   * own setting, which is true for the default cache. Models are cached
   * either way.
   */
  persistentStorage?: boolean;
  /** Reports progress reading the model from the network or a cache. */
  onModelLoadProgress?: (progress: ModelLoadProgress) => void;
  /**
   * Aborts resolving and loading the model, including storing it in the
   * cache. Creating an engine waits for a downloaded model to be stored.
   */
  signal?: AbortSignal;
}
