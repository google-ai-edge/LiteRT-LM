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

// Choosing the model file for a `hf://` URI without a path, and resolving the
// URI to a `ModelSource`. `Engine.create()` and `prefetchModel()` both use
// this, so that they load and cache the same file.

import {HuggingFaceFile, parseHuggingFaceUri, ResolvedHuggingFaceModel, resolveHuggingFaceModel, ResolveHuggingFaceModelOptions, toHuggingFaceUri} from './hugging_face.js';
import {ModelSource} from './model_source.js';

/**
 * Repos whose models are looked up on a `web` branch before `main`. Some
 * models' web versions are published on a temporary `web` branch until they
 * are merged into `main`. Only trusted repos are included so that other repos
 * don't start relying on this.
 */
// TODO: Remove once the web versions of models are on `main`.
const WEB_BRANCH_ORG = 'litert-community/';

/**
 * Hardware-specific model files, which can't run on the web: Google Tensor,
 * Intel, Qualcomm and MediaTek NPU models.
 */
const HARDWARE_SPECIFIC_FILE =
  /(^|[-_.])(google_tensor|intel|qualcomm|mediatek|npu)([-_.]|$)/i;
/** The old name for `-gpu.litertlm` files. */
const OLD_GPU_FILE = /-web\.litertlm$/i;
const GPU_FILE = /-gpu\.litertlm$/i;
/** Suffixes of repo names that aren't part of their models' names. */
const REPO_NAME_SUFFIX = /[-_](litert[-_]?lm|litert)$/i;
const INT4 = /int4/i;

/** Returns whether a model file is a `-gpu.litertlm` file. */
export function isGpuModelFile(path: string): boolean {
  return GPU_FILE.test(path);
}

/** The model file chosen from a Hugging Face repo. */
export declare interface ModelFileChoice {
  file: HuggingFaceFile;
  /** The other files that could have been chosen, in order of preference. */
  others: HuggingFaceFile[];
}

/** Options for `selectModelFile()`. */
export declare interface ModelFileSelectionOptions {
  /**
   * Restricts the files that can be chosen, e.g. to suggest a file for a
   * backend. By default, a `-gpu.litertlm` file is chosen if there is one, and
   * any other model file otherwise.
   */
  filter?: (file: HuggingFaceFile) => boolean;
}

/**
 * Chooses the model file from the files at the top level of a Hugging Face
 * repo. Returns undefined if no file matches.
 *
 * Hardware-specific files (e.g. for NPUs) and old `-web.litertlm` files are
 * never chosen. Without a filter, a `-gpu.litertlm` file is preferred. If more
 * than one file matches, the first is chosen of: the one matching a
 * `-gpu.litertlm` file, the one named after the repo, `model.litertlm`, an
 * int4 model, and then the shortest name.
 */
export function selectModelFile(
  files: HuggingFaceFile[],
  repo: string,
  options: ModelFileSelectionOptions = {},
): ModelFileChoice | undefined {
  const candidates = files.filter(
    (file) =>
      file.path.toLowerCase().endsWith('.litertlm') &&
      !HARDWARE_SPECIFIC_FILE.test(file.path) &&
      !OLD_GPU_FILE.test(file.path),
  );
  const gpuFiles = candidates.filter((file) => isGpuModelFile(file.path));
  let matching: HuggingFaceFile[];
  if (options.filter) {
    matching = candidates.filter(options.filter);
  } else {
    matching =
      gpuFiles.length > 0
        ? gpuFiles
        : candidates.filter((file) => !isGpuModelFile(file.path));
  }
  const [file, ...others] = sortModelFiles(matching, gpuFiles, repo);
  return file ? {file, others} : undefined;
}

/** Sorts model files in order of preference (see `selectModelFile()`). */
function sortModelFiles(
  files: HuggingFaceFile[],
  gpuFiles: HuggingFaceFile[],
  repo: string,
): HuggingFaceFile[] {
  const gpuFileBases = new Set(
    gpuFiles.map((file) =>
      file.path.toLowerCase().replace(GPU_FILE, '.litertlm'),
    ),
  );
  const repoName = repo
    .slice(repo.indexOf('/') + 1)
    .replace(REPO_NAME_SUFFIX, '')
    .toLowerCase();
  const getSortKey = (file: HuggingFaceFile): number[] => {
    const path = file.path.toLowerCase();
    const name = path.replace(GPU_FILE, '').replace(/\.litertlm$/, '');
    return [
      gpuFileBases.has(path) ? 0 : 1,
      name === repoName ? 0 : 1,
      name === 'model' ? 0 : 1,
      INT4.test(name) ? 0 : 1,
      path.length,
    ];
  };
  const sorted = files.map((file) => ({file, key: getSortKey(file)}));
  sorted.sort((a, b) => {
    for (let i = 0; i < a.key.length; i++) {
      if (a.key[i] !== b.key[i]) return a.key[i] - b.key[i];
    }
    return a.file.path < b.file.path ? -1 : a.file.path > b.file.path ? 1 : 0;
  });
  return sorted.map(({file}) => file);
}

function getNoModelFileMessage(uri: string, files: HuggingFaceFile[]): string {
  const modelFiles = files
    .map((file) => file.path)
    .filter((path) => /\.litertlm$/i.test(path));
  if (modelFiles.length === 0) {
    return `${uri} has no .litertlm model file`;
  }
  return (
    `${uri} has no suitable model file. Add one of ` +
    `${modelFiles.join(', ')} to the URI, e.g. ${uri}/${modelFiles[0]}`
  );
}

/** Options for `resolveHuggingFaceSource()`. */
export declare interface ResolveHuggingFaceSourceOptions {
  signal?: AbortSignal;
}

/** A `ModelSource` with a `hf://` URI, resolved to a download. */
export declare interface ResolvedHuggingFaceSource {
  /**
   * Where to download the model from, pinned to a commit, with the file's
   * SHA-256 and size, and the original source's access token and cache key.
   */
  source: ModelSource;
  huggingFace: ResolvedHuggingFaceModel;
  /**
   * The files at the top level of the repo, if the URI had no path and the
   * file was chosen from them.
   */
  files?: HuggingFaceFile[];
}

/**
 * Resolves a `ModelSource` whose URL is a `hf://` URI to a download of the
 * file at the revision's current commit, choosing the file with
 * `selectModelFile()`'s default selection if the URI has no path. The choice
 * doesn't depend on the backend the model is loaded with.
 *
 * `litert-community` repos are looked up on a `web` branch before `main`. The
 * source's `sha256` and `size`, if given, must match the file's, and its
 * `cacheKey` and `accessToken` are kept.
 *
 * For exact control over the file, give its commit and path, e.g.
 * `hf://org/repo@<commit>/<path>`, or use a plain URL.
 */
export async function resolveHuggingFaceSource(
  source: ModelSource,
  options: ResolveHuggingFaceSourceOptions = {},
): Promise<ResolvedHuggingFaceSource> {
  options.signal?.throwIfAborted();
  const ref = parseHuggingFaceUri(source.url);
  if (!ref) {
    throw new Error(
      `Invalid Hugging Face model URI: ${source.url}. Expected ` +
        'hf://<org>/<repo>[@<revision>][/<path>]',
    );
  }

  let topLevelFiles: HuggingFaceFile[] | undefined;
  const resolveOptions: ResolveHuggingFaceModelOptions = {
    selectFile: (files, revision) => {
      topLevelFiles = files;
      const uri = toHuggingFaceUri({repo: ref.repo, revision});
      const choice = selectModelFile(files, ref.repo);
      if (!choice) {
        throw new Error(getNoModelFileMessage(uri, files));
      }
      if (choice.others.length > 0) {
        console.warn(
          `Loading ${uri}/${choice.file.path}. Other model files in the ` +
            'repo, which can be loaded by URI: ' +
            choice.others.map((file) => `${uri}/${file.path}`).join(', '),
        );
      }
      return choice.file;
    },
  };
  if (source.accessToken) {
    resolveOptions.accessToken = source.accessToken;
  }
  if (options.signal) {
    resolveOptions.signal = options.signal;
  }
  if (ref.repo.toLowerCase().startsWith(WEB_BRANCH_ORG)) {
    resolveOptions.defaultRevisions = ['web', 'main'];
  }
  const huggingFace = await resolveHuggingFaceModel(ref, resolveOptions);

  const resolved = {...huggingFace.source};
  const uri = toHuggingFaceUri(huggingFace);
  if (source.sha256 !== undefined) {
    const sha256 = source.sha256.toLowerCase();
    if (resolved.sha256 !== undefined && resolved.sha256 !== sha256) {
      throw new Error(`${uri} has SHA-256 ${resolved.sha256}, not ${sha256}`);
    }
    resolved.sha256 = sha256;
  }
  if (source.size !== undefined && source.size !== resolved.size) {
    throw new Error(
      `${uri} is ${resolved.size} bytes, not ${source.size} bytes`,
    );
  }
  if (source.cacheKey !== undefined) {
    resolved.cacheKey = source.cacheKey;
  }
  return topLevelFiles
    ? {source: resolved, huggingFace, files: topLevelFiles}
    : {source: resolved, huggingFace};
}
