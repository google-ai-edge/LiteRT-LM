/**
 * Copyright 2026 The ODML Authors.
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

import {attachAsyncDispose, attachDispose} from './disposable.js';
import {Mutex} from './mutex.js';
import {ResolvedSessionConfig, wasmSessionConfigToSessionConfig} from './session_config.js';
import {Responses as WasmResponses, Session as WasmSession, unwrapWasmResult} from './wasm_binding_types.js';
import {consumeEmscriptenVectorToArray} from './wasm_utils.js';
import {assertWebGpuDeviceAlive, maybeWrapWebGpuDeviceLostError} from './webgpu_device.js';

const BUSY_MESSAGE = 'Session is busy. An operation is already in progress.';
const CLOSED_MESSAGE = 'Session is closed.';
const RESPONSES_CLOSED_MESSAGE = 'Responses is closed.';

/**
 * LiteRT-LM Session
 */
export class Session {
  readonly config: ResolvedSessionConfig;
  private isBusy = false;
  private isClosed = false;

  constructor(
      private readonly session: WasmSession,
      private readonly mutexes: {
        executor: Mutex;
      },
      private readonly webGpuDevice?: GPUDevice) {
    const wasmSessionConfig = session.getSessionConfig();
    this.config = wasmSessionConfigToSessionConfig(wasmSessionConfig);
    wasmSessionConfig.delete();
  }

  async runPrefill(inputs: string[]): Promise<void> {
    if (this.isClosed) {
      throw new Error(CLOSED_MESSAGE);
    }
    if (this.isBusy) {
      throw new Error(BUSY_MESSAGE);
    }
    assertWebGpuDeviceAlive(this.webGpuDevice);
    this.isBusy = true;
    try {
      let shouldWrapDeviceLoss = false;
      try {
        await this.mutexes.executor.acquireAndRun(async () => {
          if (this.isClosed) {
            throw new Error(CLOSED_MESSAGE);
          }
          assertWebGpuDeviceAlive(this.webGpuDevice);
          shouldWrapDeviceLoss = true;
          unwrapWasmResult(await this.session.runPrefill(inputs));
        });
      } catch (e) {
        if (shouldWrapDeviceLoss) {
          throw await maybeWrapWebGpuDeviceLostError(this.webGpuDevice, e);
        }
        throw e;
      }
    } finally {
      this.isBusy = false;
    }
  }

  async runDecode(): Promise<Responses> {
    if (this.isClosed) {
      throw new Error(CLOSED_MESSAGE);
    }
    if (this.isBusy) {
      throw new Error(BUSY_MESSAGE);
    }
    assertWebGpuDeviceAlive(this.webGpuDevice);
    this.isBusy = true;
    try {
      let shouldWrapDeviceLoss = false;
      try {
        return await this.mutexes.executor.acquireAndRun(async () => {
          if (this.isClosed) {
            throw new Error(CLOSED_MESSAGE);
          }
          assertWebGpuDeviceAlive(this.webGpuDevice);
          shouldWrapDeviceLoss = true;
          const wasmResponses: WasmResponses =
              unwrapWasmResult(await this.session.runDecode());
          return new Responses(wasmResponses);
        });
      } catch (e) {
        if (shouldWrapDeviceLoss) {
          throw await maybeWrapWebGpuDeviceLostError(this.webGpuDevice, e);
        }
        throw e;
      }
    } finally {
      this.isBusy = false;
    }
  }

  /**
   * Sends a signal to cancel any current generation.
   *
   * Reusing a `Session` after cancelling an ongoing operation is not
   * supported: the underlying session is left in a cancelled state and
   * subsequent operations may fail. Call `close()` and create a new `Session`
   * instead, or call `clone()` before starting an operation that may be
   * cancelled to preserve its state.
   */
  cancel() {
    if (this.isClosed) return;
    this.session.cancelProcess();
  }

  /**
   * Clones the session. The cloned session will have all the settings and
   * context of the original session up to the point that clone is called.
   */
  async clone(): Promise<Session> {
    if (this.isClosed) {
      throw new Error(CLOSED_MESSAGE);
    }
    if (this.isBusy) {
      throw new Error(BUSY_MESSAGE);
    }
    assertWebGpuDeviceAlive(this.webGpuDevice);
    this.isBusy = true;
    try {
      let shouldWrapDeviceLoss = false;
      try {
        return await this.mutexes.executor.acquireAndRun(() => {
          if (this.isClosed) {
            throw new Error(CLOSED_MESSAGE);
          }
          assertWebGpuDeviceAlive(this.webGpuDevice);
          shouldWrapDeviceLoss = true;
          const wasmClonedSession = unwrapWasmResult(this.session.clone());
          return new Session(
              wasmClonedSession, this.mutexes, this.webGpuDevice);
        });
      } catch (e) {
        if (shouldWrapDeviceLoss) {
          throw await maybeWrapWebGpuDeviceLostError(this.webGpuDevice, e);
        }
        throw e;
      }
    } finally {
      this.isBusy = false;
    }
  }

  /** Closes the session and releases its native resources. Idempotent. */
  async close(): Promise<void> {
    await this.mutexes.executor.acquireAndRun(() => {
      if (this.isClosed) return;
      this.isClosed = true;
      this.session.delete();
    });
  }

  /**
   * Async disposal hook delegating to `close()`. Attached at runtime only when
   * `Symbol.asyncDispose` is supported by the environment.
   */
  declare [Symbol.asyncDispose]: () => Promise<void>;
}

attachAsyncDispose(Session);

/**
 * Output texts returned by `Session.runDecode()`.
 *
 * Callers own the returned instance and must call `close()` when done to free
 * its native (Wasm) resources.
 */
export class Responses {
  private isClosed = false;

  constructor(private readonly responses: WasmResponses) {}

  getTexts(): string[] {
    if (this.isClosed) {
      throw new Error(RESPONSES_CLOSED_MESSAGE);
    }
    const texts = this.responses.getTexts();
    return consumeEmscriptenVectorToArray(texts);
  }

  /** Closes the responses object and releases its native resources. Idempotent. */
  close(): void {
    if (this.isClosed) return;
    this.isClosed = true;
    this.responses.delete();
  }

  /**
   * Sync disposal hook delegating to `close()`. Attached at runtime only when
   * `Symbol.dispose` is supported by the environment.
   */
  declare [Symbol.dispose]: () => void;
}

attachDispose(Responses);
