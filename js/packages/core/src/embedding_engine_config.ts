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

import {ModelInput} from './model_input.js';
import {ModelLoadSettings} from './model_load_settings.js';
import {Backend, EmbeddingEngineSettings as WasmEmbeddingEngineSettings} from './wasm_binding_types.js';

/**
 * LiteRT-LM EmbeddingEngineConfig
 */
export interface EmbeddingEngineConfig extends ModelLoadSettings {
  /**
   * The model: a URL, a `hf://` URI, a `ModelSource`, or the model's data.
   * Models that are downloaded are cached (see `modelCache`).
   */
  model: ModelInput;
  /**
   * Backend for the text encoder and embedder. Defaults to `Backend.GPU`. For
   * a model loaded from a `hf://` URI, it also chooses the model file, and the
   * model must use it if it's set (see `ModelInput`).
   */
  backend?: Backend;
  /**
   * Backend for the vision encoder.
   * Can be set to `Backend.CPU` or `Backend.GPU`. If unset, vision is disabled.
   */
  visionBackend?: Backend;
  /**
   * Backend for the audio encoder.
   * Can be set to `Backend.CPU` or `Backend.GPU`. If unset, audio is disabled.
   */
  audioBackend?: Backend;
  /**
   * Longest input, in tokens, that the engine must accept. Defaults to 1024.
   *
   * The engine prepares every text encoder signature between `minInputLength`
   * and this value, and rejects the model if no signature is long enough.
   */
  maxInputLength?: number;
  /**
   * Shortest input, in tokens, to prepare a signature for. Defaults to
   * `maxInputLength`, which prepares exactly one signature.
   *
   * Lowering this prepares additional shorter signatures, so that short inputs
   * run on a tighter graph instead of being padded up to `maxInputLength`.
   */
  minInputLength?: number;
  /**
   * Maximum number of vision tokens per image. Only used when vision is
   * enabled. If unset, the model's default is used.
   */
  visionTokensPerImage?: number;
  /**
   * Smallest vision signature, in tokens per image, to prepare. Defaults to
   * `visionTokensPerImage`, which prepares exactly one vision signature.
   *
   * Lowering this prepares additional smaller signatures so that small images
   * run on a tighter graph instead of being padded, but each extra signature
   * costs a lot of memory and can exceed the 4GB wasm32 limit.
   */
  minVisionTokensPerImage?: number;
  /** Number of CPU threads used by the main embedding executor. */
  numThreads?: number;
  /**
   * Whether to briefly create a WebGL context to identify the GPU when creating
   * the default WebGPU device (for example on Apple Silicon Macs in Chrome).
   * Defaults to true. Ignored if a default WebGPU device was already created.
   */
  identifyGpuWithWebGl?: boolean;
}

/** @deprecated Use `EmbeddingEngineConfig` instead. */
export type EmbeddingEngineSettings = EmbeddingEngineConfig;

/**
 * Longest input the engine accepts when the caller does not say.
 *
 * Together with defaulting `minInputLength` to `maxInputLength` this prepares
 * a single signature, which keeps a default-configured engine inside the 4GB
 * wasm32 address space.
 */
const DEFAULT_MAX_INPUT_LENGTH = 1024;

/**
 * Fills a WasmEmbeddingEngineSettings with the values from an
 * EmbeddingEngineConfig.
 */
export function fillWasmEmbeddingEngineSettingsFromEmbeddingEngineConfig(
    wasmSettings: WasmEmbeddingEngineSettings,
    settings: EmbeddingEngineConfig,
): void {
  if ('mainExecutorSettings' in settings &&
      (settings as {mainExecutorSettings?: unknown}).mainExecutorSettings !==
          undefined) {
    console.warn(
        'EmbeddingEngineConfig.mainExecutorSettings has been removed and is ' +
        'ignored. Pass numThreads as a top-level field on ' +
        'EmbeddingEngineConfig instead.');
  }

  const wasmExecutorSettings = wasmSettings.getMutableMainExecutorSettings();
  wasmExecutorSettings.setCacheDir(':nocache');

  const maxInputLength = settings.maxInputLength ?? DEFAULT_MAX_INPUT_LENGTH;
  wasmSettings.setMaxInputLength(maxInputLength);
  wasmSettings.setMinInputLength(settings.minInputLength ?? maxInputLength);
  if (settings.visionTokensPerImage !== undefined) {
    wasmSettings.setVisionTokensPerImage(settings.visionTokensPerImage);
  }
  // When unset, the engine defaults this to the vision tokens per image, which
  // may come from the model's metadata.
  if (settings.minVisionTokensPerImage !== undefined) {
    wasmSettings.setMinVisionTokensPerImage(settings.minVisionTokensPerImage);
  }

  if (settings.numThreads !== undefined) {
    wasmExecutorSettings.setNumThreads(settings.numThreads);
  }
}
