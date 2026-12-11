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

import {Cleanup} from './cleanup.js';
import {ContentPart, SUPPORTED_AUDIO_MIME_TYPES, SUPPORTED_IMAGE_MIME_TYPES} from './conversation_config.js';
import {attachAsyncDispose} from './disposable.js';
import {EmbeddingEngineConfig, fillWasmEmbeddingEngineSettingsFromEmbeddingEngineConfig} from './embedding_engine_config.js';
import {runExclusiveEngineCreation} from './engine_creation.js';
import type {LiteRtLm} from './litertlm_web.js';
import {getOrLoadGlobalLiteRtLm} from './load_litertlm.js';
import {EngineModelInput, resolveModelInput} from './model_input.js';
import {ModelLoadSettings} from './model_load_settings.js';
import {Mutex} from './mutex.js';
import {withModelAssets} from './stream_utils.js';
import {Backend, EmbeddingEngine as WasmEmbeddingEngine, InputOverflowStrategy, unwrapWasmResult, WasmEmbeddingOptions} from './wasm_binding_types.js';
import {consumeEmscriptenVectorToArray} from './wasm_utils.js';
import {assertWebGpuDeviceAlive, maybeWrapWebGpuDeviceLostError, usesWebGpuBackend} from './webgpu_device.js';

export {
  InputOverflowStrategy,
  SUPPORTED_AUDIO_MIME_TYPES,
  SUPPORTED_IMAGE_MIME_TYPES,
};

/**
 * Options for configuring the embedding computation.
 */
export interface EmbeddingOptions {
  normalize?: boolean;
  insertSpecialTokens?: boolean;
  inputOverflowStrategy?: InputOverflowStrategy;
  visionTokensPerImage?: number;
  outputSize?: number;
}

/**
 * A single input part to the embedding engine.
 */
export type SingleEmbeddingInput = string | ContentPart | Blob;

/**
 * An input or sequence of inputs to compute an embedding for.
 */
export type EmbeddingInput = SingleEmbeddingInput | SingleEmbeddingInput[];

/**
 * Result of an embedding computation.
 */
export interface EmbeddingResponse {
  embedding: number[];
  inputLength: number;
  truncatedLength?: number;
  numChunks: number;
}

function toWasmEmbeddingOptions(options?: EmbeddingOptions):
    WasmEmbeddingOptions {
  return {
    normalize: options?.normalize,
    insertSpecialTokens: options?.insertSpecialTokens,
    inputOverflowStrategy: options?.inputOverflowStrategy != null ?
        {value: options.inputOverflowStrategy} :
        undefined,
    visionTokensPerImage: options?.visionTokensPerImage,
    outputSize: options?.outputSize,
  };
}

async function normalizeInputPart(part: SingleEmbeddingInput):
    Promise<ContentPart> {
  if (typeof part === 'string') {
    return {type: 'text', text: part};
  }
  if (part instanceof Blob) {
    const mimeType = part.type.toLowerCase().split(';')[0].trim();
    if (SUPPORTED_IMAGE_MIME_TYPES.has(mimeType)) {
      const arrayBuffer = await part.arrayBuffer();
      return {type: 'image', data: arrayBuffer};
    }
    if (SUPPORTED_AUDIO_MIME_TYPES.has(mimeType)) {
      const arrayBuffer = await part.arrayBuffer();
      return {type: 'audio', data: arrayBuffer};
    }
    throw new Error(
        `Unsupported Blob mime type: "${part.type}". Supported image types: ` +
        `${[...SUPPORTED_IMAGE_MIME_TYPES].join(', ')}. Supported audio types: ` +
        `${[...SUPPORTED_AUDIO_MIME_TYPES].join(', ')}.`);
  }
  if (typeof part === 'object' && part !== null) {
    if (part.type === 'image') {
      if (part.data instanceof Blob) {
        const arrayBuffer = await part.data.arrayBuffer();
        return {type: 'image', data: arrayBuffer};
      }
      return part;
    }
    if (part.type === 'audio') {
      if (part.data instanceof Blob) {
        const arrayBuffer = await part.data.arrayBuffer();
        return {type: 'audio', data: arrayBuffer};
      }
      return part;
    }
    return part;
  }
  throw new Error(`Unsupported input part: ${JSON.stringify(part)}`);
}

async function normalizeInput(input: EmbeddingInput):
    Promise<ContentPart | ContentPart[]> {
  if (Array.isArray(input)) {
    return Promise.all(input.map((p) => normalizeInputPart(p)));
  }
  return normalizeInputPart(input);
}

const CLOSED_MESSAGE = 'EmbeddingEngine is closed.';

/**
 * LiteRT-LM Embedding Engine
 */
export class EmbeddingEngine {
  readonly settings: Omit<EmbeddingEngineConfig, keyof ModelLoadSettings>;
  private isClosed = false;
  private readonly webGpuDevice?: GPUDevice;
  private readonly mutex = new Mutex();

  private constructor(
      private readonly engine: WasmEmbeddingEngine,
      settings: EmbeddingEngineConfig,
      private readonly deleteCallback: () => void,
      webGpuDevice?: GPUDevice,
  ) {
    const {
      modelCache: _modelCache,
      persistentStorage: _persistentStorage,
      onModelLoadProgress: _onModelLoadProgress,
      signal: _signal,
      ...storedSettings
    } = settings;
    this.settings = storedSettings;
    const usesGpu = usesWebGpuBackend(settings.backend) ||
        usesWebGpuBackend(settings.visionBackend) ||
        usesWebGpuBackend(settings.audioBackend);
    this.webGpuDevice = usesGpu ? webGpuDevice : undefined;
  }

  static async create(settings: EmbeddingEngineConfig):
      Promise<EmbeddingEngine> {
    settings.signal?.throwIfAborted();
    // Resolve a hf:// URI, which chooses the file before anything is
    // downloaded, outside the engine creation mutex: it makes network requests
    // but doesn't use Wasm, so it shouldn't hold up other engines.
    const [litertlm, model] = await Promise.all([
      getOrLoadGlobalLiteRtLm(),
      resolveModelInput(settings.model, settings.backend, settings.signal),
    ]);
    settings.signal?.throwIfAborted();
    let webGpuDevice: GPUDevice|undefined;
    try {
      return await runExclusiveEngineCreation(
          litertlm.liteRtLmWasm,
          () => EmbeddingEngine.createExclusive(
              litertlm, settings, model, (device) => {
                webGpuDevice = device;
              }));
    } catch (e) {
      // Report an abort as such, rather than as the read error it causes.
      settings.signal?.throwIfAborted();
      throw await maybeWrapWebGpuDeviceLostError(webGpuDevice, e);
    }
  }

  /**
   * Creates the embedding engine. Must only be called while holding the engine
   * creation mutex (see `runExclusiveEngineCreation`).
   */
  private static async createExclusive(
      litertlm: LiteRtLm, settings: EmbeddingEngineConfig,
      model: EngineModelInput,
      onWebGpuDevice: (device: GPUDevice) => void): Promise<EmbeddingEngine> {
    settings.signal?.throwIfAborted();
    const wasm = litertlm.liteRtLmWasm;
    const backend = settings.backend ?? Backend.GPU;
    settings = {...settings, backend};

    const webGpuDeviceOptions = {
      identifyGpuWithWebGl: settings.identifyGpuWithWebGl,
    };
    let webGpuDevice: GPUDevice|undefined;
    if (usesWebGpuBackend(backend) ||
        usesWebGpuBackend(settings.visionBackend) ||
        usesWebGpuBackend(settings.audioBackend)) {
      webGpuDevice = await litertlm.ensureWebGpuDevice(webGpuDeviceOptions);
      onWebGpuDevice(webGpuDevice);
    }

    const cleanup = new Cleanup();
    try {
      // Creating the engine reads the model, so it runs while the model's
      // cache lock is held.
      const engine = await withModelAssets(
          model.model, wasm, cleanup, settings,
          async ({modelAssets, cleanupModelAssets}) => {
            const wasmSettingsResult =
                wasm.EmbeddingEngineSettings.createDefaultMultimodal(
                    modelAssets, {value: backend},
                    settings.visionBackend !== undefined ?
                        {value: settings.visionBackend} :
                        undefined,  // Skip vision backend if not set.
                    settings.audioBackend !== undefined ?
                        {value: settings.audioBackend} :
                        undefined);  // Skip audio backend if not set.
            cleanupModelAssets();
            const wasmSettings = unwrapWasmResult(wasmSettingsResult);

            const cleanupWasmSettings = cleanup.add(() => {
              wasmSettings.delete();
            });

            const resolvedBackend = wasmSettings
                                        .getMutableMainExecutorSettings()
                                        .getBackend()
                                        .value;
            model.checkBackend(resolvedBackend);
            if (!webGpuDevice && usesWebGpuBackend(resolvedBackend)) {
              webGpuDevice =
                  await litertlm.ensureWebGpuDevice(webGpuDeviceOptions);
              onWebGpuDevice(webGpuDevice);
            }
            // Report the backend the engine uses, like `Engine.settings` does.
            settings = {...settings, backend: resolvedBackend};

            fillWasmEmbeddingEngineSettingsFromEmbeddingEngineConfig(
                wasmSettings, settings);

            const wasmEngine = unwrapWasmResult(
                await wasm.EmbeddingEngine.createEngine(wasmSettings));
            cleanupWasmSettings();

            cleanup.add(() => {
              wasmEngine.delete();
            });
            return wasmEngine;
          });
      settings.signal?.throwIfAborted();
      return new EmbeddingEngine(
          engine, settings, () => cleanup.run(), webGpuDevice);
    } catch (e) {
      cleanup.run();
      throw e;
    }
  }

  async computeEmbedding(
      input: EmbeddingInput,
      options: EmbeddingOptions = {},
  ): Promise<EmbeddingResponse> {
    if (this.isClosed) {
      throw new Error(CLOSED_MESSAGE);
    }
    assertWebGpuDeviceAlive(this.webGpuDevice);
    const normalized = await normalizeInput(input);
    let shouldWrapDeviceLoss = false;
    try {
      return await this.mutex.acquireAndRun(async () => {
        if (this.isClosed) {
          throw new Error(CLOSED_MESSAGE);
        }
        assertWebGpuDeviceAlive(this.webGpuDevice);
        shouldWrapDeviceLoss = true;
        const wasmResponse =
            unwrapWasmResult(await this.engine.computeEmbedding(
                normalized, toWasmEmbeddingOptions(options)));
        const embedding =
            consumeEmscriptenVectorToArray(wasmResponse.embedding);
        return {
          embedding,
          inputLength: wasmResponse.inputLength,
          truncatedLength: wasmResponse.truncatedLength,
          numChunks: wasmResponse.numChunks,
        };
      });
    } catch (e) {
      if (shouldWrapDeviceLoss) {
        throw await maybeWrapWebGpuDeviceLostError(this.webGpuDevice, e);
      }
      throw e;
    }
  }

  async computeEmbeddingBatch(
      inputs: EmbeddingInput[],
      options: EmbeddingOptions = {},
  ): Promise<EmbeddingResponse[]> {
    if (this.isClosed) {
      throw new Error(CLOSED_MESSAGE);
    }
    assertWebGpuDeviceAlive(this.webGpuDevice);
    const normalizedBatch = await Promise.all(inputs.map(normalizeInput));
    let shouldWrapDeviceLoss = false;
    try {
      return await this.mutex.acquireAndRun(async () => {
        if (this.isClosed) {
          throw new Error(CLOSED_MESSAGE);
        }
        assertWebGpuDeviceAlive(this.webGpuDevice);
        shouldWrapDeviceLoss = true;
        const wasmResponses =
            unwrapWasmResult(await this.engine.computeEmbeddingBatch(
                normalizedBatch, toWasmEmbeddingOptions(options)));
        try {
          const responses: EmbeddingResponse[] = [];
          const count = wasmResponses.size();
          for (let i = 0; i < count; i++) {
            const wasmResp = wasmResponses.get(i);
            const embedding =
                consumeEmscriptenVectorToArray(wasmResp.embedding);
            responses.push({
              embedding,
              inputLength: wasmResp.inputLength,
              truncatedLength: wasmResp.truncatedLength,
              numChunks: wasmResp.numChunks,
            });
          }
          return responses;
        } finally {
          wasmResponses.delete();
        }
      });
    } catch (e) {
      if (shouldWrapDeviceLoss) {
        throw await maybeWrapWebGpuDeviceLostError(this.webGpuDevice, e);
      }
      throw e;
    }
  }

  /**
   * Closes the embedding engine and releases its native resources. Idempotent.
   */
  async close(): Promise<void> {
    await this.mutex.acquireAndRun(() => {
      if (this.isClosed) return;
      this.isClosed = true;
      this.deleteCallback();
    });
  }

  /**
   * Async disposal hook delegating to `close()`. Attached at runtime only when
   * `Symbol.asyncDispose` is supported by the environment.
   */
  declare [Symbol.asyncDispose]: () => Promise<void>;
}

attachAsyncDispose(EmbeddingEngine);
