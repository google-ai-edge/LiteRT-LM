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

import {isGpuModelFile, resolveHuggingFaceSource, selectModelFile} from './model_cache/hugging_face_selection.js';
import {HuggingFaceFile, ModelSource, ResolvedHuggingFaceModel, toHuggingFaceUri} from './model_cache/index.js';
import {Backend} from './wasm_binding_types.js';

/**
 * A model to load: a URL, a `hf://` URI, a `ModelSource`, or the model's data.
 *
 * A `hf://<org>/<repo>[@<revision>][/<path>]` URI loads a model from the
 * Hugging Face Hub. Without a path, the file is chosen from the `.litertlm`
 * files at the top level of the repo, whatever the engine's `backend` is: a
 * `-gpu.litertlm` file if there is one, else any other. Hardware-specific
 * files (e.g. for NPUs) are never chosen. If more than one file matches, the
 * first is chosen of: the one matching a `-gpu.litertlm` file, the one named
 * after the repo, `model.litertlm`, an int4 model, and then the shortest
 * name. A warning lists the others, which can be chosen by giving their path
 * in the URI. If no file matches, creating the engine fails before anything is
 * downloaded. `prefetchModel()` from `@litert-lm/core/model-cache` chooses the
 * same file, so a model it caches is then loaded from the cache.
 *
 * If a `backend` is given and the chosen file doesn't run on it (a
 * `-gpu.litertlm` file only runs on WebGPU, with `Backend.GPU_ARTISAN`),
 * creating the engine fails with an error that names a file in the repo that
 * does, if there is one.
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
      await resolveModelInput(model, undefined, options.signal);
  return huggingFace ? {model: resolved, huggingFace} : {model: resolved};
}

/** A `ResolvedModelInput` for creating an engine. */
export declare interface EngineModelInput extends ResolvedModelInput {
  /**
   * Checks the backend that the engine resolved the model to, once it has read
   * the model's header. Throws if the model came from a `hf://` URI and isn't
   * for the requested backend (see `checkModelBackend()`).
   */
  checkBackend: (resolvedBackend: Backend|undefined) => void;
}

/**
 * Resolves a `hf://` URI in a model input to a download URL for the default
 * file (see `ModelInput`). Other inputs are returned unchanged. `backend` is
 * the backend the user asked for, if any, which `checkBackend` checks the
 * model against.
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
  const {source: resolved, huggingFace, files} =
      await resolveHuggingFaceSource(source, {signal});
  return {
    model: resolved,
    huggingFace,
    checkBackend: resolvedBackend => {
      checkModelBackend(huggingFace, backend, resolvedBackend, files);
    },
  };
}

/**
 * Returns the model file in a Hugging Face repo that runs on a backend, to
 * suggest when the default file doesn't: a `-gpu.litertlm` file for
 * `Backend.GPU_ARTISAN`, and any other model file for other backends. Returns
 * undefined if there's none.
 */
export function findModelFileForBackend(
    files: HuggingFaceFile[], repo: string,
    backend: Backend): HuggingFaceFile|undefined {
  const gpu = backend === Backend.GPU_ARTISAN;
  return selectModelFile(
             files, repo, {filter: file => isGpuModelFile(file.path) === gpu})
      ?.file;
}

/**
 * Throws if a model loaded from a `hf://` URI resolved to a different backend
 * than the one the user asked for. An explicit backend is binding, so that a
 * model file meant for another backend isn't silently used instead.
 *
 * @param files The files at the top level of the repo, if the file was chosen
 *     from them. The error suggests the one that runs on `requested`.
 */
export function checkModelBackend(
    huggingFace: ResolvedHuggingFaceModel, requested: Backend|undefined,
    resolved: Backend|undefined, files?: HuggingFaceFile[]): void {
  if (requested === undefined || requested === resolved) return;
  const {repo, revision, path} = huggingFace;
  const fileName = path.slice(path.lastIndexOf('/') + 1);
  const artisanVsGpu =
      resolved === Backend.GPU_ARTISAN && requested === Backend.GPU;
  const problem = artisanVsGpu ?
      `${fileName} requires Backend.GPU_ARTISAN, not Backend.GPU.` :
      resolved === Backend.GPU_ARTISAN ?
      `${fileName} only runs on WebGPU.` :
      resolved === undefined ?
      `${fileName} is not a ${getBackendName(requested)} model.` :
      `${fileName} is a ${getBackendName(resolved)} model.`;
  const target = artisanVsGpu ? 'Backend.GPU' : getBackendLabel(requested);
  const found = files && findModelFileForBackend(files, repo, requested);
  const alternative = found?.path === path ? undefined : found;
  if (alternative) {
    const uri = toHuggingFaceUri({repo, revision, path: alternative.path});
    if (artisanVsGpu) {
      throw new Error(
          `${problem} Leave \`backend\` unset to use it, or load ${uri} to ` +
          'run on Backend.GPU (or to switch between CPU and GPU).');
    }
    const choice = isGpuModelFile(alternative.path) ?
        `To run on ${target}` :
        `To run on ${target}, or to switch between CPU and GPU`;
    throw new Error(`${problem} ${choice}, load ${uri} instead.`);
  }
  const repoUri = toHuggingFaceUri({repo, revision});
  if (artisanVsGpu) {
    throw new Error(
        `${problem} Leave \`backend\` unset to use it, or load a ` +
        'Backend.GPU model file by giving its path in the URI, e.g. ' +
        `${repoUri}/<file>.litertlm.`);
  }
  throw new Error(
      `${problem} To run on ${target}, load a model file for it by giving ` +
      `its path in the URI, e.g. ${repoUri}/<file>.litertlm, or leave ` +
      '`backend` unset.');
}

/** Returns a backend's name for messages, e.g. 'CPU'. */
function getBackendLabel(backend: Backend): string {
  return backend === Backend.CPU ? 'CPU' :
      backend === Backend.GPU    ? 'GPU' :
                                   getBackendName(backend);
}

/** Returns a backend's name, e.g. 'Backend.GPU'. */
function getBackendName(backend: Backend): string {
  const name =
      Object.entries(Backend).find(([, value]) => value === backend)?.[0];
  return name === undefined ? `backend ${backend}` : `Backend.${name}`;
}
