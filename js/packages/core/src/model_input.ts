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

import {isGpuModelFile, type ModelFileChoice, type ModelFileSelectionOptions, resolveHuggingFaceSource, selectModelFile as selectDefaultModelFile} from './model_cache/hugging_face_selection.js';
import {HuggingFaceFile, ModelSource, ResolvedHuggingFaceModel, toHuggingFaceUri} from './model_cache/index.js';
import {Backend} from './wasm_binding_types.js';

/**
 * A model to load: a URL, a `hf://` URI, a `ModelSource`, or the model's data.
 *
 * A `hf://<org>/<repo>[@<revision>][/<path>]` URI loads a model from the
 * Hugging Face Hub. Without a path, the file is chosen from the `.litertlm`
 * files at the top level of the repo by the engine's `backend`:
 *
 * - `Backend.GPU_ARTISAN`: a `-gpu.litertlm` file.
 * - Any other backend: a `.litertlm` file other than `-gpu.litertlm`.
 * - No backend: a `-gpu.litertlm` file if there is one, else any other.
 *
 * Hardware-specific files (e.g. for NPUs) are never chosen. If more than one
 * file matches, the first is chosen of: the one matching a `-gpu.litertlm`
 * file, the one named after the repo, `model.litertlm`, an int4 model, and
 * then the shortest name. A warning lists the others, which can be chosen by
 * giving their path in the URI. If no file matches, creating the engine fails
 * before anything is downloaded. `prefetchModel()` from
 * `@litert-lm/core/model-cache` chooses the same file as no backend does, so
 * a model it caches is then loaded from the cache by an engine created with
 * the same URI and no backend.
 *
 * For exact control over the file, give its commit and path, e.g.
 * `hf://org/repo@<commit>/<path>`, or use a plain URL.
 *
 * A `ModelSource` can have a `hf://` URI as its `url`, e.g. to give an access
 * token or to check the file's SHA-256.
 *
 * Models that are downloaded are cached (see `ModelLoadSettings.modelCache`).
 * A model from a `hf://` URI is cached by its SHA-256, so it's only downloaded
 * again if the file changes, and then only the sections that changed.
 *
 * A `Blob` (including a `File`, e.g. from the File System Access API) or a
 * `ReadableStream` is never cached or hashed: it's loaded as is. To copy a
 * local file into the cache, so that it's then loaded from there by URL, use
 * `importModel()` from `@litert-lm/core/model-cache`.
 */
export type ModelInput = string|ModelSource|Blob|ReadableStream<Uint8Array>;

/**
 * A model that's ready to load: a URL, a `ModelSource`, or the model's data,
 * but never a `hf://` URI.
 */
export type ResolvedModel = string|ModelSource|Blob|ReadableStream<Uint8Array>;

/** A `ModelInput` with any `hf://` URI resolved to a download URL. */
export declare interface ResolvedModelInput {
  model: ResolvedModel;
  /** The Hugging Face model it resolved to, if it was a `hf://` URI. */
  huggingFace?: ResolvedHuggingFaceModel;
}

/** Options for `resolveModel()`. */
export declare interface ResolveModelOptions {
  /**
   * The backend the model will be loaded with. For a `hf://` URI without a
   * path, it chooses the file like `Engine.create()` does (see `ModelInput`).
   */
  backend?: Backend;
  /** Aborts resolving. */
  signal?: AbortSignal;
}

/**
 * Resolves a `hf://` URI to the file that `Engine.create()` would load for it,
 * pinned to the revision's current commit, without downloading the file.
 * Other inputs are returned unchanged.
 *
 * Use this e.g. to show which file will be loaded, or to download or cache a
 * model yourself. Loading the resolved model loads the same file even if the
 * revision moves later.
 */
export async function resolveModel(
    model: ModelInput, options: ResolveModelOptions = {}):
    Promise<ResolvedModelInput> {
  const {model: resolved, huggingFace} =
      await resolveModelInput(model, options.backend, options.signal);
  return huggingFace ? {model: resolved, huggingFace} : {model: resolved};
}

/** A `ResolvedModelInput` for creating an engine. */
export declare interface EngineModelInput extends ResolvedModelInput {
  /**
   * Checks the backend that the engine resolved the model to, once it has read
   * the model's header. Throws if the model came from a `hf://` URI and isn't
   * for the requested backend (see `checkModelBackend()`).
   */
  checkBackend: (resolvedBackend: Backend) => void;
}

/**
 * Resolves a `hf://` URI in a model input to a download URL for the file
 * chosen by `backend`, which is the backend the user asked for, if any. Other
 * inputs are returned unchanged.
 *
 * This makes network requests for `hf://` URIs, but doesn't use Wasm.
 */
export async function resolveModelInput(
    model: ModelInput, backend: Backend|undefined,
    signal?: AbortSignal): Promise<EngineModelInput> {
  signal?.throwIfAborted();
  const source = typeof model === 'string' ? {url: model} :
      model instanceof Blob || model instanceof ReadableStream ? undefined :
                                                                 model;
  if (!source?.url.startsWith('hf://')) {
    return {model, checkBackend: () => {}};
  }
  const {source: resolved, huggingFace} = await resolveHuggingFaceSource(
      source, {...getBackendFileSelection(backend), signal});
  return {
    model: resolved,
    huggingFace,
    checkBackend: resolvedBackend => {
      checkModelBackend(huggingFace, backend, resolvedBackend);
    },
  };
}

/**
 * Returns how to choose a `hf://` model file for a backend: a `-gpu.litertlm`
 * file for `Backend.GPU_ARTISAN`, and any other model file for other backends.
 * Without a backend, the default selection is used, which `prefetchModel()`
 * also uses.
 */
function getBackendFileSelection(backend: Backend|undefined):
    ModelFileSelectionOptions {
  if (backend === undefined) return {};
  const gpu = backend === Backend.GPU_ARTISAN;
  return {
    filter: file => isGpuModelFile(file.path) === gpu,
    filterDescription: getBackendName(backend),
  };
}

/**
 * Chooses the model file for a backend from the files at the top level of a
 * Hugging Face repo, as described in `ModelInput`. Returns undefined if no
 * file matches.
 */
export function selectModelFile(
    files: HuggingFaceFile[], repo: string,
    backend: Backend|undefined): ModelFileChoice|undefined {
  return selectDefaultModelFile(files, repo, getBackendFileSelection(backend));
}

/**
 * Throws if a model loaded from a `hf://` URI resolved to a different backend
 * than the one the user asked for. An explicit backend is binding, so that a
 * model file meant for another backend isn't silently used instead.
 */
export function checkModelBackend(
    huggingFace: ResolvedHuggingFaceModel, requested: Backend|undefined,
    resolved: Backend): void {
  if (requested === undefined || requested === resolved) return;
  throw new Error(
      `${toHuggingFaceUri(huggingFace)} is a ${getBackendName(resolved)} ` +
      `model, but ${getBackendName(requested)} was requested. Choose ` +
      'another file, or leave `backend` unset to use the model\'s backend.');
}

/** Returns a backend's name, e.g. 'Backend.GPU'. */
function getBackendName(backend: Backend): string {
  const name =
      Object.entries(Backend).find(([, value]) => value === backend)?.[0];
  return name === undefined ? `backend ${backend}` : `Backend.${name}`;
}
