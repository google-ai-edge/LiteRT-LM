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
import {checkWebGpuDeviceLost, trackWebGpuDevice, WebGpuDeviceLostError} from './webgpu_device.js';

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
 * Sets up the default WebGPU device for the LiteRT LM Wasm module.
 *
 * Engines call this automatically. If LiteRT-LM is already loaded (via
 * `loadLiteRtLm()` or `Engine.create()`), this creates the default WebGPU
 * device immediately; if a WebGPU device is already configured and alive, this
 * is a no-op, and if the previously configured device (including a
 * caller-supplied custom `preinitializedWebGPUDevice`) has been lost, calling
 * this resets the Wasm module's cached device handle and replaces it with a
 * fresh default WebGPU device in-place without reloading Wasm. (In contrast,
 * `Engine.create()` and `EmbeddingEngine.create()` only auto-recreate the
 * managed default device and reject with `WebGpuDeviceLostError` if a custom
 * device is lost.) If called before LiteRT-LM is loaded, `options` are saved
 * and applied when LiteRT-LM creates its default WebGPU device without
 * triggering Wasm loading. You can also pass `identifyGpuWithWebGl` directly on
 * `EngineConfig`, `EmbeddingEngineConfig`, or `LoadLiteRtLmOptions`.
 */
export async function setupDefaultWebGpuDevice(
    options?: WebGpuDeviceOptions): Promise<void> {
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
 * Runs LiteRt LM models in the browser.
 */
export class LiteRtLm {
  static DEFAULT_WASM_PATH = 'https://cdn.jsdelivr.net/npm/@litert-lm/core@0.12.1/wasm';

  readonly liteRtLmWasm: LiteRtLmWasm;
  private defaultWebGpuDeviceOptions: WebGpuDeviceOptions;
  private defaultWebGpuDevice?: GPUDevice;
  private lastTrackedWebGpuDevice?: GPUDevice;
  private pendingDefaultDeviceSetup?: Promise<void>;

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

  /**
   * Sets up the default WebGPU device on the Wasm module. If an existing
   * configured device (including a caller-supplied custom
   * `preinitializedWebGPUDevice`) has been lost, resets the cached handle and
   * replaces it with a fresh default WebGPU device in-place.
   */
  async setupDefaultWebGpuDevice(options: WebGpuDeviceOptions = {}):
      Promise<void> {
    // Share the in-flight setup across concurrent callers; options passed while
    // a setup is already pending are ignored.
    if (this.pendingDefaultDeviceSetup) {
      return this.pendingDefaultDeviceSetup;
    }
    const setupPromise = this.setupDefaultWebGpuDeviceInternal(options);
    this.pendingDefaultDeviceSetup = setupPromise;
    try {
      await setupPromise;
    } finally {
      if (this.pendingDefaultDeviceSetup === setupPromise) {
        this.pendingDefaultDeviceSetup = undefined;
      }
    }
  }

  /**
   * Ensures a live WebGPU device is configured on the Wasm module and returns
   * it. Automatically creates (or recreates, if lost) the default device. If a
   * caller-provided custom `preinitializedWebGPUDevice` is lost, throws
   * `WebGpuDeviceLostError` instead of silently replacing it.
   */
  async ensureWebGpuDevice(options?: WebGpuDeviceOptions): Promise<GPUDevice> {
    const existing = this.liteRtLmWasm.preinitializedWebGPUDevice;
    if (existing && existing !== this.defaultWebGpuDevice) {
      trackWebGpuDevice(existing);
      const lostInfo = await checkWebGpuDeviceLost(existing);
      if (lostInfo) {
        throw new WebGpuDeviceLostError(lostInfo);
      }
      if (existing !== this.lastTrackedWebGpuDevice) {
        this.clearCachedWebGpuDeviceId();
        this.lastTrackedWebGpuDevice = existing;
      }
      return existing;
    }
    await this.setupDefaultWebGpuDevice(options);
    const device = this.liteRtLmWasm.preinitializedWebGPUDevice;
    if (!device) {
      throw new Error('Failed to initialize the default WebGPU device.');
    }
    return device;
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

  private async setupDefaultWebGpuDeviceInternal(options: WebGpuDeviceOptions):
      Promise<void> {
    const existing = this.liteRtLmWasm.preinitializedWebGPUDevice;
    if (existing) {
      trackWebGpuDevice(existing);
      const lostInfo = await checkWebGpuDeviceLost(existing);
      if (!lostInfo) {
        if (existing !== this.lastTrackedWebGpuDevice) {
          this.clearCachedWebGpuDeviceId();
          this.lastTrackedWebGpuDevice = existing;
        }
        return;
      }
      this.clearCachedWebGpuDeviceId();
      this.liteRtLmWasm.preinitializedWebGPUDevice = undefined;
      this.defaultWebGpuDevice = undefined;
      this.lastTrackedWebGpuDevice = undefined;
    } else if (this.lastTrackedWebGpuDevice !== undefined) {
      this.clearCachedWebGpuDeviceId();
      this.defaultWebGpuDevice = undefined;
      this.lastTrackedWebGpuDevice = undefined;
    }

    const resolvedOptions: WebGpuDeviceOptions = {
      ...this.defaultWebGpuDeviceOptions,
      ...(options.identifyGpuWithWebGl !== undefined ?
          {identifyGpuWithWebGl: options.identifyGpuWithWebGl} :
          {}),
    };
    const device = await createDefaultWebGpuDevice(resolvedOptions);
    trackWebGpuDevice(device);
    this.defaultWebGpuDeviceOptions = resolvedOptions;
    this.liteRtLmWasm.preinitializedWebGPUDevice = device;
    this.defaultWebGpuDevice = device;
    this.lastTrackedWebGpuDevice = device;
  }

  private clearCachedWebGpuDeviceId(): void {
    if (this.liteRtLmWasm.resetPreinitializedWebGpuDevice) {
      this.liteRtLmWasm.resetPreinitializedWebGpuDevice();
    } else if (this.liteRtLmWasm.WebGPU) {
      this.liteRtLmWasm.WebGPU.preinitializedDeviceId = undefined;
    }
  }
}

attachDispose(LiteRtLm);
