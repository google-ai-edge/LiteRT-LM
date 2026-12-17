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

import {getGlobalLiteRtLm} from './global_litertlm.js';
import {ModelInput} from './model_input.js';
import {ModelLoadSettings} from './model_load_settings.js';
import {SpeculativeDecodingConfig, speculativeDecodingConfigToWasm, wasmSpeculativeDecodingConfigToConfig} from './speculative_decoding_config.js';
import {RecursiveRequired} from './types.js';
import {ActivationDataType, type AdvancedSettings, Backend, type CpuConfig, EngineSettings as WasmEngineSettings, GpuArtisanConfig as WasmGpuArtisanConfig, type GpuConfig, KvCacheType, unwrapWasmResult} from './wasm_binding_types.js';
import {consumeEmscriptenVectorToArray, fillEmscriptenVector} from './wasm_utils.js';

// Re-export these types since they're already compatible with JS.
export {ActivationDataType, AdvancedSettings, CpuConfig, GpuConfig, KvCacheType};

/**
 * LiteRT-LM GpuArtisanConfig
 */
export interface GpuArtisanConfig extends
    Omit<WasmGpuArtisanConfig, 'supported_lora_ranks'|'kv_cache_type'> {
  // We replace the EmscriptenVector and EmscriptenEnumElement with plain JS
  // types for better JS interop.
  supported_lora_ranks: number[];
  kv_cache_type: KvCacheType;
}

/**
 * LiteRT-LM EngineConfig
 */
export interface EngineConfig extends ModelLoadSettings {
  /**
   * The model: a URL, a `hf://` URI, a `ModelSource`, or the model's data.
   * Models that are downloaded are cached (see `modelCache`).
   */
  model: ModelInput;
  /**
   * Backend for the model. Defaults to `Backend.GPU`. It doesn't affect which
   * file a `hf://` URI loads, but if it's set, that file must run on it (see
   * `ModelInput`).
   */
  backend?: Backend;
  /**
   * Maximum number of tokens (input + output, i.e., KV cache size). If unset,
   * uses the model or engine default.
   */
  maxNumTokens?: number;
  /**
   * Maximum number of images in a conversation (until the context is reset).
   * Required for vision input with `Backend.GPU_ARTISAN` models, which reserve
   * space for this many images' embeddings up front. If unset, uses the model
   * or engine default.
   */
  maxNumImages?: number;
  /**
   * Activation precision for the text model on GPU backends (`Backend.GPU` and
   * `Backend.GPU_ARTISAN`), such as `ActivationDataType.FLOAT16` or
   * `ActivationDataType.FLOAT32`.
   *
   * If unset, the runtime uses the model section's preferred activation type if
   * present, or `ActivationDataType.FLOAT16` otherwise. Ignored on
   * `Backend.CPU`.
   */
  activationDataType?: ActivationDataType;
  /**
   * Experimental. KV cache quantization type (`KvCacheType.DEFAULT` or
   * `KvCacheType.INT8`) for global attention layers on supported Artisan GPU
   * models. If `KvCacheType.INT8` is chosen for a non-Artisan-GPU model, a
   * warning is logged and execution continues with the default KV cache.
   */
  kvCacheType?: KvCacheType;
  /**
   * Backend for the vision encoder. Can be `Backend.CPU` or `Backend.GPU`.
   * If unset, vision input is disabled.
   */
  visionBackend?: Backend;
  /**
   * Activation precision for the vision encoder when `visionBackend` is
   * `Backend.GPU`, such as `ActivationDataType.FLOAT16` or
   * `ActivationDataType.FLOAT32`.
   *
   * If unset, the runtime uses the model section's preferred activation type if
   * present, or `ActivationDataType.FLOAT32` otherwise. Ignored when vision is
   * disabled or when `visionBackend` is `Backend.CPU`.
   */
  visionActivationDataType?: ActivationDataType;
  /**
   * Maximum number of vision tokens per image. Only used when vision is
   * enabled. If unset, the model's default is used.
   */
  maxVisionTokensPerImage?: number;
  /**
   * Smallest vision signature, in tokens per image, to prepare. Defaults to
   * `maxVisionTokensPerImage`, which prepares exactly one vision signature.
   *
   * Lowering this prepares additional smaller signatures so that small images
   * run on a tighter graph instead of being padded, but each extra signature
   * costs a lot of memory and can exceed the 4GB wasm32 limit.
   */
  minVisionTokensPerImage?: number;
  /**
   * Backend for the audio encoder. Can be `Backend.CPU` or `Backend.GPU`.
   * If unset, audio input is disabled.
   */
  audioBackend?: Backend;
  /**
   * Activation precision for the audio encoder when `audioBackend` is
   * `Backend.GPU`, such as `ActivationDataType.FLOAT16` or
   * `ActivationDataType.FLOAT32`.
   *
   * If unset, the runtime uses the model section's preferred activation type if
   * present, or `ActivationDataType.FLOAT32` otherwise. Ignored when audio is
   * disabled or when `audioBackend` is `Backend.CPU`.
   */
  audioActivationDataType?: ActivationDataType;
  /**
   * Backend-specific configuration overrides for the main LLM executor.
   *
   * Must match the shape for `backend` (`Backend.CPU`, `Backend.GPU`, or
   * `Backend.GPU_ARTISAN`). Only defined fields are overlaid onto the C++
   * defaults; unset fields keep the C++ defaults.
   */
  backendConfig?: Partial<CpuConfig>|Partial<GpuConfig>|
      Partial<GpuArtisanConfig>;
  /** Backend used for token sampling. */
  samplerBackend?: Backend;
  /** Advanced executor settings overrides. */
  advancedSettings?: Partial<AdvancedSettings>;
  benchmarkEnabled?: boolean;
  /**
   * The default speculative decoding (e.g. Multi-Token Prediction (MTP))
   * configuration of the engine's sessions. Each session can override any field
   * with `SessionConfig.speculativeDecodingConfig`. Fields left unset use the
   * runtime defaults (mode `SpeculativeDecodingMode.OFF`).
   *
   * Speculative decoding requires a model that contains a drafter, such as
   * Gemma 4 with an MTP drafter, and only supports a single output candidate.
   * Modes `ON` and `ADAPTIVE` load the drafter when the engine is created. If
   * the mode is `OFF`, the drafter is not loaded, and sessions can not enable
   * speculative decoding later.
   */
  speculativeDecodingConfig?: SpeculativeDecodingConfig;
  /**
   * Whether to briefly create a WebGL context to identify the GPU when creating
   * the default WebGPU device (for example on Apple Silicon Macs in Chrome).
   * Defaults to true. Ignored if a default WebGPU device was already created.
   */
  identifyGpuWithWebGl?: boolean;
}

/** @deprecated Use `EngineConfig` instead. */
export type EngineSettings = EngineConfig;

type OptionalEngineConfigKeys =
    'activationDataType'|'kvCacheType'|'visionBackend'|
    'visionActivationDataType'|'maxVisionTokensPerImage'|
    'minVisionTokensPerImage'|'audioBackend'|'audioActivationDataType'|
    'speculativeDecodingConfig'|'identifyGpuWithWebGl';

/**
 * EngineConfig with all defaults resolved. Fields that have no default
 * (e.g. vision settings when vision is disabled) remain optional. Settings
 * that only affect loading the model are omitted.
 */
export type ResolvedEngineConfig = RecursiveRequired<Omit<
    EngineConfig,
    OptionalEngineConfigKeys|'model'|keyof ModelLoadSettings>>&
    Pick<EngineConfig, OptionalEngineConfigKeys|'model'>;

/** @deprecated Use `ResolvedEngineConfig` instead. */
export type ResolvedEngineSettings = ResolvedEngineConfig;

function overlayDefined<T extends object>(base: T, overrides: Partial<T>): T {
  const result = {...base};
  for (const key of Object.keys(overrides) as Array<keyof T>) {
    const value = overrides[key];
    if (value !== undefined) {
      result[key] = value;
    }
  }
  return result;
}

/**
 * Fills a WasmEngineSettings with the values from an EngineConfig.
 */
export function fillWasmEngineSettingsFromEngineConfig(
    wasmEngineSettings: WasmEngineSettings, engineSettings: EngineConfig,
    backend: Backend, wasm = getGlobalLiteRtLm().liteRtLmWasm): void {
  // This function only fills an existing WasmEngineSettings object because
  // constructing the WasmEngineSettings object requires loading the model file,
  // and that is best handled in the Engine class.
  if ('mainExecutorSettings' in engineSettings &&
      (engineSettings as {mainExecutorSettings?: unknown})
          .mainExecutorSettings !== undefined) {
    console.warn(
        'EngineConfig.mainExecutorSettings has been removed and is ignored. ' +
        'Pass maxNumTokens, maxNumImages, samplerBackend, backendConfig, and ' +
        'advancedSettings as top-level fields on EngineConfig instead.');
  }

  const wasmExecutorSettings =
      wasmEngineSettings.getMutableMainExecutorSettings();
  wasmExecutorSettings.setCacheDir(':nocache');  // Not supported in JS.

  if (engineSettings.benchmarkEnabled) {
    wasmEngineSettings.enableBenchmark();
  }

  if (engineSettings.activationDataType !== undefined) {
    wasmExecutorSettings.setActivationDataType(
        {value: engineSettings.activationDataType});
  }
  if (engineSettings.visionActivationDataType !== undefined) {
    wasmEngineSettings.getMutableVisionExecutorSettings()
        ?.setActivationDataType(
            {value: engineSettings.visionActivationDataType});
  }
  if (engineSettings.audioActivationDataType !== undefined) {
    wasmEngineSettings.getMutableAudioExecutorSettings()?.setActivationDataType(
        {value: engineSettings.audioActivationDataType});
  }

  if (engineSettings.maxVisionTokensPerImage !== undefined) {
    wasmEngineSettings.setMaxVisionTokensPerImage(
        engineSettings.maxVisionTokensPerImage);
  }
  if (engineSettings.minVisionTokensPerImage !== undefined) {
    wasmEngineSettings.setMinVisionTokensPerImage(
        engineSettings.minVisionTokensPerImage);
  }

  const requestedKvCacheType = engineSettings.kvCacheType ??
      (engineSettings.backendConfig as Partial<GpuArtisanConfig>|undefined)
          ?.kv_cache_type;
  if (requestedKvCacheType === KvCacheType.INT8 &&
      backend !== Backend.GPU_ARTISAN) {
    console.warn(
        'INT8 KV cache is not supported for this model; continuing with default KV cache.');
  }

  if (engineSettings.maxNumTokens !== undefined) {
    wasmExecutorSettings.setMaxNumTokens(engineSettings.maxNumTokens);
  }
  if (engineSettings.maxNumImages !== undefined) {
    wasmExecutorSettings.setMaxNumImages(engineSettings.maxNumImages);
  }

  if (engineSettings.samplerBackend !== undefined) {
    wasmExecutorSettings.setSamplerBackend(
        {value: engineSettings.samplerBackend});
  }
  if (engineSettings.backendConfig !== undefined) {
    // Overlay only caller-defined fields onto the C++ default backend config
    // already initialized on `wasmExecutorSettings`, keeping C++ as the
    // single source of truth for unset fields.
    const backendConfig = engineSettings.backendConfig;
    if (backend === Backend.CPU) {
      const baseCpuConfig =
          unwrapWasmResult(wasmExecutorSettings.getBackendConfigCpu());
      wasmExecutorSettings.setBackendConfigCpu(
          overlayDefined(baseCpuConfig, backendConfig as Partial<CpuConfig>));
    } else if (backend === Backend.GPU) {
      const baseGpuConfig =
          unwrapWasmResult(wasmExecutorSettings.getBackendConfigGpu());
      wasmExecutorSettings.setBackendConfigGpu(
          overlayDefined(baseGpuConfig, backendConfig as Partial<GpuConfig>));
    } else if (backend === Backend.GPU_ARTISAN) {
      const partialGpuArtisanConfig =
          backendConfig as Partial<GpuArtisanConfig>;
      if (partialGpuArtisanConfig.num_draft_tokens !== undefined) {
        const n = partialGpuArtisanConfig.num_draft_tokens;
        if (!Number.isInteger(n) || n < 0 || n > 16) {
          throw new Error(
              `num_draft_tokens must be an integer in [0, 16], but got ${n}.`);
        }
      }
      const baseGpuArtisanConfig =
          unwrapWasmResult(wasmExecutorSettings.getBackendConfigGpuArtisan());
      let loraRanksVec = baseGpuArtisanConfig.supported_lora_ranks;
      try {
        if (partialGpuArtisanConfig.supported_lora_ranks !== undefined) {
          const replacement = new wasm.VectorUint32();
          const previous = loraRanksVec;
          loraRanksVec = replacement;
          previous.delete();
          fillEmscriptenVector(
              partialGpuArtisanConfig.supported_lora_ranks, loraRanksVec);
        }
        const {
          supported_lora_ranks: _,
          kv_cache_type: _kvCacheType,
          ...scalarOverrides
        } = partialGpuArtisanConfig;
        const wasmGpuArtisanConfig: WasmGpuArtisanConfig = {
          ...overlayDefined(baseGpuArtisanConfig, scalarOverrides),
          supported_lora_ranks: loraRanksVec,
          ...(requestedKvCacheType !== undefined ?
                  {kv_cache_type: {value: requestedKvCacheType}} :
                  {}),
        };
        wasmExecutorSettings.setBackendConfigGpuArtisan(wasmGpuArtisanConfig);
      } finally {
        loraRanksVec.delete();
      }
    }
  }
  if (engineSettings.advancedSettings !== undefined) {
    // The advanced settings are unset until the engine is created, so fall
    // back to the C++ defaults.
    const defaultAdv = wasmExecutorSettings.getAdvancedSettings() ??
        wasm.createDefaultAdvancedSettings();
    wasmExecutorSettings.setAdvancedSettings(
        overlayDefined(defaultAdv, engineSettings.advancedSettings));
  }

  if (backend === Backend.GPU_ARTISAN &&
      engineSettings.kvCacheType !== undefined &&
      engineSettings.backendConfig === undefined) {
    const wasmGpuArtisanConfig =
        unwrapWasmResult(wasmExecutorSettings.getBackendConfigGpuArtisan());
    wasmGpuArtisanConfig.kv_cache_type = {value: engineSettings.kvCacheType};
    wasmExecutorSettings.setBackendConfigGpuArtisan(wasmGpuArtisanConfig);
    wasmGpuArtisanConfig.supported_lora_ranks.delete();
  }

  if (engineSettings.speculativeDecodingConfig !== undefined) {
    wasmEngineSettings.setSpeculativeDecodingConfig(
        speculativeDecodingConfigToWasm(
            engineSettings.speculativeDecodingConfig));
  }
}

/**
 * Converts a WasmEngineSettings to a ResolvedEngineConfig.
 *
 * Fields are populated with the WASM object's values, which may be default
 * values if they were not set. Advanced settings that have not been set yet
 * (i.e. before the engine is created) are filled with the C++ defaults.
 *
 * The returned value omits the `model` field since its TS representation is a
 * URL or stream, which does not match what the WASM object holds.
 */
export function wasmEngineSettingsToEngineConfig(
    wasmEngineSettings: WasmEngineSettings,
    wasm = getGlobalLiteRtLm().liteRtLmWasm):
    Omit<ResolvedEngineConfig, 'model'> {
  const wasmExecutorSettings =
      wasmEngineSettings.getMutableMainExecutorSettings();

  let backendConfig: CpuConfig|GpuConfig|GpuArtisanConfig;
  let backend: Backend;
  // This isn't ideal, but there's no way to get what backend config is set.
  const cpuConfig = wasmExecutorSettings.getBackendConfigCpu();
  if (!(cpuConfig instanceof Error)) {
    backendConfig = cpuConfig;
    backend = Backend.CPU;
  } else {
    const gpuConfig = wasmExecutorSettings.getBackendConfigGpu();
    if (!(gpuConfig instanceof Error)) {
      backendConfig = gpuConfig;
      backend = Backend.GPU;
    } else {
      const wasmGpuArtisanConfig =
          wasmExecutorSettings.getBackendConfigGpuArtisan();
      if (wasmGpuArtisanConfig instanceof Error) {
        throw new Error('Unsupported backend config');
      }
      backendConfig = {
        ...wasmGpuArtisanConfig,
        supported_lora_ranks: consumeEmscriptenVectorToArray(
            wasmGpuArtisanConfig.supported_lora_ranks),
        kv_cache_type: wasmGpuArtisanConfig.kv_cache_type.value,
      };
      backend = Backend.GPU_ARTISAN;
    }
  }

  const visionSettings = wasmEngineSettings.getMutableVisionExecutorSettings();
  const audioSettings = wasmEngineSettings.getMutableAudioExecutorSettings();
  return {
    backend,
    maxNumTokens: wasmExecutorSettings.getMaxNumTokens(),
    maxNumImages: wasmExecutorSettings.getMaxNumImages(),
    activationDataType: wasmExecutorSettings.getActivationDataType()?.value,
    visionBackend: wasmEngineSettings.getVisionBackend()?.value,
    visionActivationDataType: visionSettings?.getActivationDataType()?.value,
    maxVisionTokensPerImage: wasmEngineSettings.getMaxVisionTokensPerImage(),
    minVisionTokensPerImage: wasmEngineSettings.getMinVisionTokensPerImage(),
    audioBackend: wasmEngineSettings.getAudioBackend()?.value,
    audioActivationDataType: audioSettings?.getActivationDataType()?.value,
    samplerBackend: wasmExecutorSettings.getSamplerBackend().value,
    backendConfig,
    advancedSettings: wasmExecutorSettings.getAdvancedSettings() ??
        wasm.createDefaultAdvancedSettings(),
    benchmarkEnabled: wasmEngineSettings.isBenchmarkEnabled(),
    speculativeDecodingConfig: wasmSpeculativeDecodingConfigToConfig(
        wasmEngineSettings.getSpeculativeDecodingConfig()),
  };
}
