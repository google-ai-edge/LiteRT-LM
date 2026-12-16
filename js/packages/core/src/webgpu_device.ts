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

import {Backend} from './wasm_binding_types.js';

interface TrackedDeviceState {
  lostInfo?: GPUDeviceLostInfo;
}

const trackedDevices = new WeakMap<GPUDevice, TrackedDeviceState>();

// In browsers, an in-flight WebGPU operation (e.g. `mapAsync`) can reject on
// an earlier task than `device.lost` resolves. When wrapping a failure, wait
// briefly for `device.lost` so mid-flight device loss is surfaced reliably.
const DEVICE_LOST_ERROR_RACE_TIMEOUT_MS = 50;

/**
 * An error thrown when a WebGPU operation is attempted on a lost GPUDevice.
 *
 * When a WebGPU device is lost, close any existing GPU engines (and their
 * conversations/sessions) and recreate the engine to recover.
 */
export class WebGpuDeviceLostError extends Error {
  readonly code = 'WEBGPU_DEVICE_LOST';
  readonly reason: GPUDeviceLostReason;

  constructor(info: GPUDeviceLostInfo, options?: ErrorOptions) {
    const detail = info.message ? `: ${info.message}` : '';
    super(
        `WebGPU device was lost (reason: ${info.reason})${detail}. ` +
            'Close the affected engine and recreate it to recover.',
        options);
    this.name = 'WebGpuDeviceLostError';
    this.reason = info.reason;
  }
}

/**
 * Returns whether `backend` executes on WebGPU.
 */
export function usesWebGpuBackend(backend: Backend|undefined): boolean {
  return backend === Backend.GPU || backend === Backend.GPU_ARTISAN;
}

/**
 * Starts monitoring `device.lost` so subsequent checks can detect device loss
 * synchronously once the promise settles.
 */
export function trackWebGpuDevice(device: GPUDevice): void {
  if (trackedDevices.has(device)) {
    return;
  }
  const state: TrackedDeviceState = {};
  trackedDevices.set(device, state);
  if (device.lost && typeof device.lost.then === 'function') {
    void device.lost.then((info) => {
      state.lostInfo = info;
    });
  }
}

/**
 * Returns the `GPUDeviceLostInfo` if `device` is already known to be lost.
 */
export function getWebGpuDeviceLostInfo(
    device: GPUDevice|undefined): GPUDeviceLostInfo|undefined {
  if (!device) {
    return undefined;
  }
  return trackedDevices.get(device)?.lostInfo;
}

/**
 * Checks whether `device` is lost, yielding one microtask if `device.lost` has
 * already settled before the tracking callback ran.
 */
export async function checkWebGpuDeviceLost(
    device: GPUDevice|undefined): Promise<GPUDeviceLostInfo|undefined> {
  if (!device) {
    return undefined;
  }
  trackWebGpuDevice(device);
  const existing = trackedDevices.get(device)?.lostInfo;
  if (existing) {
    return existing;
  }
  if (!device.lost || typeof device.lost.then !== 'function') {
    return undefined;
  }
  const lostInfo = await Promise.race([
    device.lost,
    Promise.resolve(undefined),
  ]);
  if (lostInfo) {
    const state = trackedDevices.get(device);
    if (state) {
      state.lostInfo = lostInfo;
    }
  }
  return lostInfo;
}

/**
 * Throws `WebGpuDeviceLostError` if `device` is already known to be lost.
 */
export function assertWebGpuDeviceAlive(device: GPUDevice|undefined): void {
  const lostInfo = getWebGpuDeviceLostInfo(device);
  if (lostInfo) {
    throw new WebGpuDeviceLostError(lostInfo);
  }
}

async function waitForWebGpuDeviceLost(
    device: GPUDevice,
    timeoutMs: number): Promise<GPUDeviceLostInfo|undefined> {
  const existing = await checkWebGpuDeviceLost(device);
  if (existing) {
    return existing;
  }
  if (!device.lost || typeof device.lost.then !== 'function' ||
      timeoutMs <= 0) {
    return undefined;
  }
  let timerId: ReturnType<typeof setTimeout>|undefined;
  try {
    const lostInfo = await Promise.race([
      device.lost,
      new Promise<undefined>((resolve) => {
        timerId = setTimeout(() => {
          resolve(undefined);
        }, timeoutMs);
      }),
    ]);
    if (lostInfo) {
      const state = trackedDevices.get(device);
      if (state) {
        state.lostInfo = lostInfo;
      }
    }
    return lostInfo;
  } finally {
    if (timerId !== undefined) {
      clearTimeout(timerId);
    }
  }
}

/**
 * Wraps `originalError` in a `WebGpuDeviceLostError` if `device` has been lost,
 * preserving `originalError` as `cause`; otherwise returns `originalError`.
 */
export async function maybeWrapWebGpuDeviceLostError(
    device: GPUDevice|undefined, originalError: unknown): Promise<unknown> {
  if (!device || originalError instanceof WebGpuDeviceLostError) {
    return originalError;
  }
  const lostInfo =
      await waitForWebGpuDeviceLost(device, DEVICE_LOST_ERROR_RACE_TIMEOUT_MS);
  if (lostInfo) {
    return new WebGpuDeviceLostError(lostInfo, {cause: originalError});
  }
  return originalError;
}
