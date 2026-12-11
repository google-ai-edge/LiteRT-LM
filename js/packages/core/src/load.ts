/**
 * Copyright 2025 Google LLC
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

import {createWasmLib, type FileLocator} from '@litertjs/utils';

import {LiteRtLm} from './litertlm_web.js';
import {appendPathSegment, pathToString, UrlPath} from './url_path_utils.js';
import {supportsFeature} from './wasm_feature_detect.js';

const WASM_JS_FILE_NAME = 'litertlm_wasm_internal.js';
const WASM_JS_COMPAT_FILE_NAME = 'litertlm_wasm_compat_internal.js';
const WASM_JS_ASYNCIFY_FILE_NAME = 'litertlm_wasm_asyncify_internal.js';
const WASM_JS_COMPAT_ASYNCIFY_FILE_NAME =
    'litertlm_wasm_compat_asyncify_internal.js';

/**
 * Options for loading LiteRT-LM's Wasm module.
 **/
export interface LoadOptions {}

/**
 * Creates an Emscripten `FileLocator` that resolves Wasm assets (such as the
 * `.wasm` binary) relative to the directory containing `jsFilePath`.
 *
 * Without an explicit `locateFile`, Emscripten defaults to `scriptDirectory`,
 * which in a Web Worker is derived from `self.location.href` (the worker
 * script's URL) rather than the loaded Wasm loader script's URL.
 */
export function createWasmFileLocator(
    jsFilePath: string,
    baseUrl: string|null = getDefaultBaseUrl() ?? null): FileLocator {
  let directoryUrl: URL|undefined;
  try {
    const resolvedJsFileUrl =
        baseUrl ? new URL(jsFilePath, baseUrl) : new URL(jsFilePath);
    directoryUrl = new URL('.', resolvedJsFileUrl);
  } catch {
    // Fall back to string manipulation when `jsFilePath` cannot be resolved to
    // a hierarchical URL (for example, a relative path with no base URL or a
    // `blob:` base URL).
  }

  if (directoryUrl) {
    const base = directoryUrl;
    return {
      locateFile: (filename: string) => new URL(filename, base).href,
    };
  }

  const pathWithoutQueryOrHash = jsFilePath.split(/[?#]/, 1)[0];
  const lastSlash = pathWithoutQueryOrHash.lastIndexOf('/');
  const directoryPrefix =
      lastSlash >= 0 ? pathWithoutQueryOrHash.slice(0, lastSlash + 1) : '';
  return {
    locateFile: (filename: string) => `${directoryPrefix}${filename}`,
  };
}

/**
 * Returns the base URL used to resolve relative resource paths in the current
 * browsing context.
 */
function getDefaultBaseUrl(): string|undefined {
  return (typeof document !== 'undefined' && document.baseURI) ||
      globalThis.location?.href;
}

/**
 * Load the LiteRtLm library with WASM from the given URL. Does not set the
 * global LiteRtLm instance.
 */
export async function load(
    path: UrlPath, options?: LoadOptions): Promise<LiteRtLm> {
  const pathString = pathToString(path);
  const relaxedSimd = await supportsFeature('relaxedSimd');
  const jspi = await supportsFeature('jspi');
  let fileName = '';
  if (relaxedSimd) {
    fileName = jspi ? WASM_JS_FILE_NAME : WASM_JS_ASYNCIFY_FILE_NAME;
  } else {
    fileName =
        jspi ? WASM_JS_COMPAT_FILE_NAME : WASM_JS_COMPAT_ASYNCIFY_FILE_NAME;
  }

  let jsFilePath = path;
  if (pathString.endsWith('.wasm')) {
    throw new Error(
        'Please load the `.js` file corresponding to the `.wasm` file, or ' +
        'load the directory containing it.');
  } else if (!pathString.endsWith('.js')) {
    jsFilePath = appendPathSegment(path, fileName);
  }

  const fileLocator = createWasmFileLocator(pathToString(jsFilePath));
  return createWasmLib(
      LiteRtLm, jsFilePath, /* assetLoaderScript= */ null,
      /* glCanvas= */ null, fileLocator);
}