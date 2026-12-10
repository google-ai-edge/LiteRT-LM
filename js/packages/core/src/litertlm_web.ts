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

import {createDefaultWebGpuDevice, WasmModule} from '@litertjs/utils';
// Placeholder for internal dependency on trusted resource url

import {attachDispose} from './disposable.js';
import {getGlobalLiteRtLm, hasGlobalLiteRtLm} from './global_litertlm.js';
import {LiteRtLmWasm} from './wasm_binding_types.js';

/** Options for `setupDefaultWebGpuDevice`. */
export declare interface WebGpuDeviceOptions {
  /**
   * Whether to briefly create a WebGL context to identify the GPU, when the
   * browser's WebGPU adapter info is too generic to pick the right kernels
   * (for example on Apple Silicon Macs in Chrome). Defaults to true.
   *
   * The probe runs at most once per page and releases its context right away,
   * but it takes one of the page's limited WebGL context slots while it runs.
   */
  identifyGpuWithWebGl?: boolean;
}

let pendingDefaultWebGpuDeviceOptions: WebGpuDeviceOptions|undefined;

/**
 * Set up the default WebGPU device for the LiteRT LM Wasm module.
 *
 * Engines call this automatically. If LiteRT-LM is already loaded (via
 * `loadLiteRtLm()` or `Engine.create()`), this creates the default WebGPU
 * device immediately (later calls do nothing once the device exists). If called
 * before LiteRT-LM is loaded, `options` are saved and applied when LiteRT-LM
 * creates its default WebGPU device without triggering Wasm loading. You can
 * also pass `identifyGpuWithWebGl` directly on `EngineSettings`,
 * `EmbeddingEngineSettings`, or `LoadLiteRtLmOptions`.
 */
export async function setupDefaultWebGpuDevice(options?: WebGpuDeviceOptions) {
  if (hasGlobalLiteRtLm()) {
    await getGlobalLiteRtLm().setupDefaultWebGpuDevice(options);
    return;
  }
  if (options?.identifyGpuWithWebGl !== undefined) {
    pendingDefaultWebGpuDeviceOptions = {
      ...pendingDefaultWebGpuDeviceOptions,
      identifyGpuWithWebGl: options.identifyGpuWithWebGl,
    };
  }
}

/**
 * Run LiteRt LM models in the browser.
 */
export class LiteRtLm {
  readonly liteRtLmWasm: LiteRtLmWasm;
  static DEFAULT_WASM_PATH = 'https://cdn.jsdelivr.net/npm/@litert-lm/core@0.12.1/wasm';
  private defaultWebGpuDeviceOptions: WebGpuDeviceOptions;

  constructor(wasmModule: WasmModule) {
    this.liteRtLmWasm = wasmModule as LiteRtLmWasm;
    this.liteRtLmWasm.setupLogging();
    this.defaultWebGpuDeviceOptions = {...pendingDefaultWebGpuDeviceOptions};
    pendingDefaultWebGpuDeviceOptions = undefined;
  }

  /**
   * Sets default `WebGpuDeviceOptions` applied when `setupDefaultWebGpuDevice`
   * is called without an explicit override.
   */
  setDefaultWebGpuDeviceOptions(options: WebGpuDeviceOptions) {
    if (options.identifyGpuWithWebGl !== undefined) {
      this.defaultWebGpuDeviceOptions = {
        ...this.defaultWebGpuDeviceOptions,
        identifyGpuWithWebGl: options.identifyGpuWithWebGl,
      };
    }
  }

  /**
   * Clears any pending options saved before Wasm loaded. Internal use only.
   */
  static _clearPendingWebGpuDeviceOptions() {
    pendingDefaultWebGpuDeviceOptions = undefined;
  }

  async setupDefaultWebGpuDevice(options: WebGpuDeviceOptions = {}) {
    if (this.liteRtLmWasm.preinitializedWebGPUDevice) {
      return;
    }
    const resolvedOptions: WebGpuDeviceOptions = {
      ...this.defaultWebGpuDeviceOptions,
      ...(options.identifyGpuWithWebGl !== undefined ?
          {identifyGpuWithWebGl: options.identifyGpuWithWebGl} :
          {}),
    };
    this.liteRtLmWasm.preinitializedWebGPUDevice =
        await createDefaultWebGpuDevice(resolvedOptions);
  }

  /** Closes the LiteRT-LM runtime instance. */
  close(): void {
    // no op for now.
  }

  /**
   * Sync disposal hook delegating to `close()`. Attached at runtime only when
   * `Symbol.dispose` is supported by the environment.
   */
  declare [Symbol.dispose]: () => void;
}

attachDispose(LiteRtLm);
