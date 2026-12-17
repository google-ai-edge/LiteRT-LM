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

import {ActivationDataType, Backend, fillWasmEngineSettingsFromEngineConfig, type GpuArtisanConfig, KvCacheType, LiteRtLm, loadLiteRtLm, SpeculativeDecodingMode, unloadLiteRtLm, type Wasm, wasmEngineSettingsToEngineConfig} from '@litert-lm/core';
// Placeholder for internal dependency on trusted resource url

import {Cleanup} from './cleanup.js';
import {createStreamingModelAssets} from './stream_utils.js';
import {unwrapWasmResult} from './wasm_binding_types.js';

describe('EngineSettings', () => {
  let liteRtLm: LiteRtLm;
  let cleanup: Cleanup;
  let modelAssets: Wasm.ModelAssets;

  beforeAll(async () => {
    unloadLiteRtLm();
    liteRtLm = await loadLiteRtLm('/wasm');
    cleanup = new Cleanup();
    ({modelAssets} = await createStreamingModelAssets(
         new Blob([]), liteRtLm.liteRtLmWasm, cleanup));
  });

  afterAll(() => {
    cleanup.run();
  });

  it('creates EngineSettings', async () => {
    const engineSettings = unwrapWasmResult(
        await liteRtLm.liteRtLmWasm.EngineSettings.createDefault(
            modelAssets, liteRtLm.liteRtLmWasm.Backend.CPU));
    expect(engineSettings).toBeDefined();
    engineSettings.delete();
  });

  async function resolveWith(
      wasmBackend: Wasm.EmscriptenEnumElement<Backend>, backend: Backend,
      overrides?: Partial<
          Parameters<typeof fillWasmEngineSettingsFromEngineConfig>[1]>) {
    const wasmSettings = unwrapWasmResult(
        await liteRtLm.liteRtLmWasm.EngineSettings.createDefault(
            modelAssets, wasmBackend));
    try {
      fillWasmEngineSettingsFromEngineConfig(
          wasmSettings, {
            model: '/path/to/model',
            backend,
            ...overrides,
          },
          backend, liteRtLm.liteRtLmWasm);
      return wasmEngineSettingsToEngineConfig(
          wasmSettings, liteRtLm.liteRtLmWasm);
    } finally {
      wasmSettings.delete();
    }
  }

  it('produces identical CPU backendConfig defaults when omitted, empty, or partial',
     async () => {
       const wasmCpu = liteRtLm.liteRtLmWasm.Backend.CPU;
       const omitted = await resolveWith(wasmCpu, Backend.CPU);
       const emptyOverrides = await resolveWith(wasmCpu, Backend.CPU, {});
       const emptyBackendConfig =
           await resolveWith(wasmCpu, Backend.CPU, {backendConfig: {}});
       const undefinedFieldConfig = await resolveWith(wasmCpu, Backend.CPU, {
         backendConfig: {number_of_threads: undefined},
       });

       expect(omitted.backendConfig).toEqual({
         kv_increment_size: 16,
         prefill_chunk_size: -1,
         number_of_threads: 4,
       });
       expect(emptyOverrides).toEqual(omitted);
       expect(emptyBackendConfig).toEqual(omitted);
       expect(undefinedFieldConfig).toEqual(omitted);

       const partial = await resolveWith(wasmCpu, Backend.CPU, {
         backendConfig: {number_of_threads: 2},
       });
       expect(partial.backendConfig).toEqual({
         ...omitted.backendConfig,
         number_of_threads: 2,
       });
     });

  it('produces identical GPU backendConfig defaults when omitted, empty, or partial',
     async () => {
       const wasmGpu = liteRtLm.liteRtLmWasm.Backend.GPU;
       const omitted = await resolveWith(wasmGpu, Backend.GPU);
       const emptyOverrides = await resolveWith(wasmGpu, Backend.GPU, {});
       const emptyBackendConfig =
           await resolveWith(wasmGpu, Backend.GPU, {backendConfig: {}});
       const undefinedFieldConfig = await resolveWith(wasmGpu, Backend.GPU, {
         backendConfig: {max_top_k: undefined},
       });

       expect(omitted.backendConfig).toEqual({
         max_top_k: 64,
         external_tensor_mode: false,
       });
       expect(emptyOverrides).toEqual(omitted);
       expect(emptyBackendConfig).toEqual(omitted);
       expect(undefinedFieldConfig).toEqual(omitted);

       const partial = await resolveWith(wasmGpu, Backend.GPU, {
         backendConfig: {max_top_k: 3},
       });
       expect(partial.backendConfig).toEqual({
         ...omitted.backendConfig,
         max_top_k: 3,
       });
     });

  it('produces identical GPU_ARTISAN backendConfig defaults when omitted, empty, or partial',
     async () => {
       const wasmGpuArtisan = liteRtLm.liteRtLmWasm.Backend.GPU_ARTISAN;
       const omitted = await resolveWith(wasmGpuArtisan, Backend.GPU_ARTISAN);
       const emptyOverrides =
           await resolveWith(wasmGpuArtisan, Backend.GPU_ARTISAN, {});
       const emptyBackendConfig = await resolveWith(
           wasmGpuArtisan, Backend.GPU_ARTISAN, {backendConfig: {}});
       const undefinedFieldConfig =
           await resolveWith(wasmGpuArtisan, Backend.GPU_ARTISAN, {
             backendConfig: {
               max_top_k: undefined,
               use_autosized_ringbuffers: undefined,
               supported_lora_ranks: undefined,
               head_chunked_attention_mib: undefined,
               kv_cache_type: undefined,
               num_draft_tokens: undefined,
             },
           });

       expect(omitted.backendConfig).toEqual({
         num_output_candidates: 1,
         wait_for_weight_uploads: false,
         num_decode_steps_per_sync: 1,
         sequence_batch_size: 0,
         supported_lora_ranks: [],
         max_top_k: 64,
         enable_decode_logits: false,
         enable_external_embeddings: false,
         use_submodel: false,
         use_autosized_ringbuffers: false,
         head_chunked_attention_mib: 0,
         kv_cache_type: KvCacheType.DEFAULT,
         num_draft_tokens: 0,
       });
       expect(emptyOverrides).toEqual(omitted);
       expect(emptyBackendConfig).toEqual(omitted);
       expect(undefinedFieldConfig).toEqual(omitted);

       const partialTopK =
           await resolveWith(wasmGpuArtisan, Backend.GPU_ARTISAN, {
             backendConfig: {max_top_k: 5},
           });
       expect(partialTopK.backendConfig).toEqual({
         ...omitted.backendConfig,
         max_top_k: 5,
       });

       const partialLoraAndRingbuffers =
           await resolveWith(wasmGpuArtisan, Backend.GPU_ARTISAN, {
             backendConfig: {
               supported_lora_ranks: [4, 8],
               use_autosized_ringbuffers: true,
             },
           });
       expect(partialLoraAndRingbuffers.backendConfig).toEqual({
         ...omitted.backendConfig,
         supported_lora_ranks: [4, 8],
         use_autosized_ringbuffers: true,
       });
     });

  it('propagates VectorUint32 allocation errors without double-deleting base supported_lora_ranks',
     async () => {
       const wasmSettings = unwrapWasmResult(
           await liteRtLm.liteRtLmWasm.EngineSettings.createDefault(
               modelAssets, liteRtLm.liteRtLmWasm.Backend.GPU_ARTISAN));
       const allocError = new Error('WASM VectorUint32 out of memory');
       const throwingWasm: Wasm.LiteRtLmWasm = {
         ...liteRtLm.liteRtLmWasm,
         VectorUint32: class {
           constructor() {
             throw allocError;
           }
         } as unknown as Wasm.LiteRtLmWasm['VectorUint32'],
       };

       try {
         expect(
             () => fillWasmEngineSettingsFromEngineConfig(
                 wasmSettings, {
                   model: '/path/to/model',
                   backend: Backend.GPU_ARTISAN,
                   backendConfig: {supported_lora_ranks: [4, 8]},
                 },
                 Backend.GPU_ARTISAN, throwingWasm))
             .toThrow(allocError);
       } finally {
         wasmSettings.delete();
       }
     });

  it('round-trips head_chunked_attention_mib on GPU_ARTISAN', async () => {
    for (const value of [-1, 0, 512]) {
      const wasmSettings = unwrapWasmResult(
          await liteRtLm.liteRtLmWasm.EngineSettings.createDefault(
              modelAssets, liteRtLm.liteRtLmWasm.Backend.GPU_ARTISAN));
      fillWasmEngineSettingsFromEngineConfig(
          wasmSettings, {
            model: '/path/to/model',
            backend: Backend.GPU_ARTISAN,
            backendConfig: {head_chunked_attention_mib: value},
          },
          Backend.GPU_ARTISAN, liteRtLm.liteRtLmWasm);
      const gpuArtisanConfig =
          wasmEngineSettingsToEngineConfig(wasmSettings).backendConfig as
          GpuArtisanConfig;
      expect(gpuArtisanConfig.head_chunked_attention_mib).toBe(value);
      wasmSettings.delete();
    }
  });

  it('round-trips num_draft_tokens on GPU_ARTISAN', async () => {
    for (const value of [0, 3, 6]) {
      const wasmSettings = unwrapWasmResult(
          await liteRtLm.liteRtLmWasm.EngineSettings.createDefault(
              modelAssets, liteRtLm.liteRtLmWasm.Backend.GPU_ARTISAN));
      fillWasmEngineSettingsFromEngineConfig(
          wasmSettings, {
            model: '/path/to/model',
            backend: Backend.GPU_ARTISAN,
            backendConfig: {num_draft_tokens: value},
          },
          Backend.GPU_ARTISAN, liteRtLm.liteRtLmWasm);
      const gpuArtisanConfig =
          wasmEngineSettingsToEngineConfig(wasmSettings).backendConfig as
          GpuArtisanConfig;
      expect(gpuArtisanConfig.num_draft_tokens).toBe(value);
      wasmSettings.delete();
    }
  });

  it('rejects invalid num_draft_tokens on GPU_ARTISAN', async () => {
    for (const value of [-1, 17, 1.5, Number.NaN, Number.POSITIVE_INFINITY,
                         2 ** 32 + 5]) {
      const wasmSettings = unwrapWasmResult(
          await liteRtLm.liteRtLmWasm.EngineSettings.createDefault(
              modelAssets, liteRtLm.liteRtLmWasm.Backend.GPU_ARTISAN));
      try {
        expect(
            () => fillWasmEngineSettingsFromEngineConfig(
                wasmSettings, {
                  model: '/path/to/model',
                  backend: Backend.GPU_ARTISAN,
                  backendConfig: {num_draft_tokens: value},
                },
                Backend.GPU_ARTISAN, liteRtLm.liteRtLmWasm))
            .toThrowError(/num_draft_tokens must be an integer in \[0, 16\]/);
      } finally {
        wasmSettings.delete();
      }
    }
  });

  it('round-trips kv_cache_type on GPU_ARTISAN', async () => {
    for (const value of [KvCacheType.INT8, KvCacheType.DEFAULT]) {
      const wasmSettings = unwrapWasmResult(
          await liteRtLm.liteRtLmWasm.EngineSettings.createDefault(
              modelAssets, liteRtLm.liteRtLmWasm.Backend.GPU_ARTISAN));
      fillWasmEngineSettingsFromEngineConfig(
          wasmSettings, {
            model: '/path/to/model',
            backend: Backend.GPU_ARTISAN,
            backendConfig: {kv_cache_type: value},
          },
          Backend.GPU_ARTISAN, liteRtLm.liteRtLmWasm);
      const gpuArtisanConfig =
          wasmEngineSettingsToEngineConfig(wasmSettings).backendConfig as
          GpuArtisanConfig;
      expect(gpuArtisanConfig.kv_cache_type).toBe(value);
      wasmSettings.delete();

      const wasmTopLevel = unwrapWasmResult(
          await liteRtLm.liteRtLmWasm.EngineSettings.createDefault(
              modelAssets, liteRtLm.liteRtLmWasm.Backend.GPU_ARTISAN));
      fillWasmEngineSettingsFromEngineConfig(
          wasmTopLevel, {
            model: '/path/to/model',
            backend: Backend.GPU_ARTISAN,
            kvCacheType: value,
          },
          Backend.GPU_ARTISAN, liteRtLm.liteRtLmWasm);
      const topLevelConfig =
          wasmEngineSettingsToEngineConfig(wasmTopLevel).backendConfig as
          GpuArtisanConfig;
      expect(topLevelConfig.kv_cache_type).toBe(value);
      wasmTopLevel.delete();
    }
  });

  it('warns and continues when KvCacheType.INT8 is selected on non-Artisan backends',
     async () => {
       const warnSpy = spyOn(console, 'warn');
       for (const [wasmBackend, backend] of [
                [liteRtLm.liteRtLmWasm.Backend.CPU, Backend.CPU],
                [liteRtLm.liteRtLmWasm.Backend.GPU, Backend.GPU],
       ] as const) {
         const wasmSettings = unwrapWasmResult(
             await liteRtLm.liteRtLmWasm.EngineSettings.createDefault(
                 modelAssets, wasmBackend));
         warnSpy.calls.reset();
         fillWasmEngineSettingsFromEngineConfig(
             wasmSettings, {
               model: '/path/to/model',
               backend,
               kvCacheType: KvCacheType.INT8,
             },
             backend, liteRtLm.liteRtLmWasm);
         expect(warnSpy).toHaveBeenCalledTimes(1);
         expect(warnSpy.calls.mostRecent().args[0])
             .toContain('INT8 KV cache is not supported for this model');

         warnSpy.calls.reset();
         fillWasmEngineSettingsFromEngineConfig(
             wasmSettings, {
               model: '/path/to/model',
               backend,
               kvCacheType: KvCacheType.DEFAULT,
             },
             backend, liteRtLm.liteRtLmWasm);
         expect(warnSpy).not.toHaveBeenCalled();
         wasmSettings.delete();
       }
     });

  it('round-trips top-level maxNumTokens', async () => {
    const wasmSettings = unwrapWasmResult(
        await liteRtLm.liteRtLmWasm.EngineSettings.createDefault(
            modelAssets, liteRtLm.liteRtLmWasm.Backend.CPU));
    try {
      fillWasmEngineSettingsFromEngineConfig(
          wasmSettings, {
            model: '/path/to/model',
            backend: Backend.CPU,
            maxNumTokens: 256,
          },
          Backend.CPU, liteRtLm.liteRtLmWasm);
      const resolved = wasmEngineSettingsToEngineConfig(wasmSettings);
      expect(resolved.maxNumTokens).toBe(256);
    } finally {
      wasmSettings.delete();
    }
  });

  it('round-trips top-level maxNumImages', async () => {
    const wasmSettings = unwrapWasmResult(
        await liteRtLm.liteRtLmWasm.EngineSettings.createDefault(
            modelAssets, liteRtLm.liteRtLmWasm.Backend.GPU_ARTISAN));
    try {
      fillWasmEngineSettingsFromEngineConfig(
          wasmSettings, {
            model: '/path/to/model',
            backend: Backend.GPU_ARTISAN,
            maxNumImages: 5,
          },
          Backend.GPU_ARTISAN, liteRtLm.liteRtLmWasm);
      const resolved = wasmEngineSettingsToEngineConfig(wasmSettings);
      expect(resolved.maxNumImages).toBe(5);
    } finally {
      wasmSettings.delete();
    }
  });

  it('round-trips multimodal vision settings', async () => {
    const wasmSettings = unwrapWasmResult(
        await liteRtLm.liteRtLmWasm.EngineSettings.createDefaultMultimodal(
            modelAssets, liteRtLm.liteRtLmWasm.Backend.GPU,
            liteRtLm.liteRtLmWasm.Backend.CPU, undefined));
    fillWasmEngineSettingsFromEngineConfig(
        wasmSettings, {
          model: '/path/to/model',
          backend: Backend.GPU,
          visionBackend: Backend.CPU,
          maxVisionTokensPerImage: 280,
          minVisionTokensPerImage: 140,
        },
        Backend.GPU, liteRtLm.liteRtLmWasm);
    const resolved = wasmEngineSettingsToEngineConfig(wasmSettings);
    expect(resolved.visionBackend).toBe(Backend.CPU);
    expect(resolved.maxVisionTokensPerImage).toBe(280);
    expect(resolved.minVisionTokensPerImage).toBe(140);
    wasmSettings.delete();
  });

  it('round-trips multimodal audio settings', async () => {
    const wasmSettings = unwrapWasmResult(
        await liteRtLm.liteRtLmWasm.EngineSettings.createDefaultMultimodal(
            modelAssets, liteRtLm.liteRtLmWasm.Backend.GPU, undefined,
            liteRtLm.liteRtLmWasm.Backend.CPU));
    fillWasmEngineSettingsFromEngineConfig(
        wasmSettings, {
          model: '/path/to/model',
          backend: Backend.GPU,
          audioBackend: Backend.CPU,
        },
        Backend.GPU, liteRtLm.liteRtLmWasm);
    const resolved = wasmEngineSettingsToEngineConfig(wasmSettings);
    expect(resolved.audioBackend).toBe(Backend.CPU);
    expect(resolved.visionBackend).toBeUndefined();
    wasmSettings.delete();
  });

  it('leaves vision and audio backends unset for text-only settings',
     async () => {
       const wasmSettings = unwrapWasmResult(
           await liteRtLm.liteRtLmWasm.EngineSettings.createDefault(
               modelAssets, liteRtLm.liteRtLmWasm.Backend.CPU));
       const resolved = wasmEngineSettingsToEngineConfig(wasmSettings);
       expect(resolved.visionBackend).toBeUndefined();
       expect(resolved.audioBackend).toBeUndefined();
       wasmSettings.delete();
     });

  it('leaves activation data types unset by default', async () => {
    const wasmSettings = unwrapWasmResult(
        await liteRtLm.liteRtLmWasm.EngineSettings.createDefaultMultimodal(
            modelAssets, liteRtLm.liteRtLmWasm.Backend.GPU,
            liteRtLm.liteRtLmWasm.Backend.GPU,
            liteRtLm.liteRtLmWasm.Backend.GPU));
    fillWasmEngineSettingsFromEngineConfig(
        wasmSettings, {
          model: '/path/to/model',
          backend: Backend.GPU,
          visionBackend: Backend.GPU,
          audioBackend: Backend.GPU,
        },
        Backend.GPU, liteRtLm.liteRtLmWasm);
    const resolved = wasmEngineSettingsToEngineConfig(wasmSettings);
    expect(resolved.activationDataType).toBeUndefined();
    expect(resolved.visionActivationDataType).toBeUndefined();
    expect(resolved.audioActivationDataType).toBeUndefined();
    wasmSettings.delete();
  });

  it('round-trips activationDataType on GPU and GPU_ARTISAN', async () => {
    for (const [wasmBackend, backend, activationDataType] of [
             [
               liteRtLm.liteRtLmWasm.Backend.GPU,
               Backend.GPU,
               ActivationDataType.FLOAT32,
             ],
             [
               liteRtLm.liteRtLmWasm.Backend.GPU_ARTISAN,
               Backend.GPU_ARTISAN,
               ActivationDataType.FLOAT16,
             ],
    ] as const) {
      const wasmSettings = unwrapWasmResult(
          await liteRtLm.liteRtLmWasm.EngineSettings.createDefault(
              modelAssets, wasmBackend));
      fillWasmEngineSettingsFromEngineConfig(
          wasmSettings, {
            model: '/path/to/model',
            backend,
            activationDataType,
          },
          backend, liteRtLm.liteRtLmWasm);
      expect(wasmEngineSettingsToEngineConfig(wasmSettings)
                 .activationDataType)
          .toBe(activationDataType);
      wasmSettings.delete();
    }
  });

  it('round-trips multimodal visionActivationDataType and audioActivationDataType',
     async () => {
       const wasmSettings = unwrapWasmResult(
           await liteRtLm.liteRtLmWasm.EngineSettings.createDefaultMultimodal(
               modelAssets, liteRtLm.liteRtLmWasm.Backend.GPU,
               liteRtLm.liteRtLmWasm.Backend.GPU,
               liteRtLm.liteRtLmWasm.Backend.GPU));
       fillWasmEngineSettingsFromEngineConfig(
           wasmSettings, {
             model: '/path/to/model',
             backend: Backend.GPU,
             activationDataType: ActivationDataType.FLOAT32,
             visionBackend: Backend.GPU,
             visionActivationDataType: ActivationDataType.FLOAT16,
             audioBackend: Backend.GPU,
             audioActivationDataType: ActivationDataType.FLOAT32,
           },
           Backend.GPU, liteRtLm.liteRtLmWasm);
       const resolved = wasmEngineSettingsToEngineConfig(wasmSettings);
       expect(resolved.activationDataType).toBe(ActivationDataType.FLOAT32);
       expect(resolved.visionActivationDataType)
           .toBe(ActivationDataType.FLOAT16);
       expect(resolved.audioActivationDataType)
           .toBe(ActivationDataType.FLOAT32);
       wasmSettings.delete();
     });

  it('ignores visionActivationDataType and audioActivationDataType when disabled',
     async () => {
       const wasmSettings = unwrapWasmResult(
           await liteRtLm.liteRtLmWasm.EngineSettings.createDefault(
               modelAssets, liteRtLm.liteRtLmWasm.Backend.GPU));
       fillWasmEngineSettingsFromEngineConfig(
           wasmSettings, {
             model: '/path/to/model',
             backend: Backend.GPU,
             visionActivationDataType: ActivationDataType.FLOAT16,
             audioActivationDataType: ActivationDataType.FLOAT32,
           },
           Backend.GPU, liteRtLm.liteRtLmWasm);
       const resolved = wasmEngineSettingsToEngineConfig(wasmSettings);
       expect(resolved.visionBackend).toBeUndefined();
       expect(resolved.visionActivationDataType).toBeUndefined();
       expect(resolved.audioBackend).toBeUndefined();
       expect(resolved.audioActivationDataType).toBeUndefined();
       wasmSettings.delete();
     });

  it('leaves the speculative decoding config unset by default', async () => {
    const wasmSettings = unwrapWasmResult(
        await liteRtLm.liteRtLmWasm.EngineSettings.createDefault(
            modelAssets, liteRtLm.liteRtLmWasm.Backend.GPU));
    fillWasmEngineSettingsFromEngineConfig(
        wasmSettings, {model: '/path/to/model', backend: Backend.GPU},
        Backend.GPU, liteRtLm.liteRtLmWasm);
    expect(wasmSettings.getSpeculativeDecodingConfig())
        .toEqual({mode: undefined, lenience: undefined});
    expect(wasmEngineSettingsToEngineConfig(wasmSettings)
               .speculativeDecodingConfig)
        .toEqual({});
    wasmSettings.delete();
  });

  it('resolves unset advanced settings to the C++ defaults', async () => {
    const wasmSettings = unwrapWasmResult(
        await liteRtLm.liteRtLmWasm.EngineSettings.createDefault(
            modelAssets, liteRtLm.liteRtLmWasm.Backend.GPU));
    expect(wasmSettings.getMutableMainExecutorSettings().getAdvancedSettings())
        .toBeUndefined();
    const defaultAdvanced =
        liteRtLm.liteRtLmWasm.createDefaultAdvancedSettings();
    expect(
        wasmEngineSettingsToEngineConfig(wasmSettings, liteRtLm.liteRtLmWasm)
            .advancedSettings)
        .toEqual(defaultAdvanced);

    fillWasmEngineSettingsFromEngineConfig(
        wasmSettings, {
          model: '/path/to/model',
          backend: Backend.GPU,
          advancedSettings: {num_threads_to_upload: undefined},
        },
        Backend.GPU, liteRtLm.liteRtLmWasm);
    expect(
        wasmEngineSettingsToEngineConfig(wasmSettings, liteRtLm.liteRtLmWasm)
            .advancedSettings)
        .toEqual(defaultAdvanced);
    wasmSettings.delete();
  });

  it('round-trips the speculative decoding config', async () => {
    const wasmSettings = unwrapWasmResult(
        await liteRtLm.liteRtLmWasm.EngineSettings.createDefault(
            modelAssets, liteRtLm.liteRtLmWasm.Backend.GPU));
    fillWasmEngineSettingsFromEngineConfig(
        wasmSettings, {
          model: '/path/to/model',
          backend: Backend.GPU,
          speculativeDecodingConfig: {
            mode: SpeculativeDecodingMode.ADAPTIVE,
            lenience: 0.5,
          },
        },
        Backend.GPU, liteRtLm.liteRtLmWasm);
    expect(wasmSettings.getSpeculativeDecodingConfig().mode)
        .toBe(liteRtLm.liteRtLmWasm.SpeculativeDecodingMode.ADAPTIVE);
    expect(wasmEngineSettingsToEngineConfig(wasmSettings)
               .speculativeDecodingConfig)
        .toEqual({mode: SpeculativeDecodingMode.ADAPTIVE, lenience: 0.5});
    wasmSettings.delete();
  });

  it('keeps the speculative decoding config when advancedSettings are set',
     async () => {
       const wasmSettings = unwrapWasmResult(
           await liteRtLm.liteRtLmWasm.EngineSettings.createDefault(
               modelAssets, liteRtLm.liteRtLmWasm.Backend.GPU));
       fillWasmEngineSettingsFromEngineConfig(
           wasmSettings, {
             model: '/path/to/model',
             backend: Backend.GPU,
             speculativeDecodingConfig: {mode: SpeculativeDecodingMode.ON},
             advancedSettings: {num_threads_to_upload: 2},
           },
           Backend.GPU, liteRtLm.liteRtLmWasm);
       const resolved = wasmEngineSettingsToEngineConfig(wasmSettings);
       expect(resolved.speculativeDecodingConfig)
           .toEqual({mode: SpeculativeDecodingMode.ON});
       expect(resolved.advancedSettings.num_threads_to_upload).toBe(2);
       wasmSettings.delete();
     });

  it('rejects an out-of-range lenience', async () => {
    const wasmSettings = unwrapWasmResult(
        await liteRtLm.liteRtLmWasm.EngineSettings.createDefault(
            modelAssets, liteRtLm.liteRtLmWasm.Backend.GPU));
    expect(
        () => fillWasmEngineSettingsFromEngineConfig(
            wasmSettings, {
              model: '/path/to/model',
              backend: Backend.GPU,
              speculativeDecodingConfig: {lenience: 1.5},
            },
            Backend.GPU, liteRtLm.liteRtLmWasm))
        .toThrowError(/lenience must be in \[0, 1\]/);
    wasmSettings.delete();
  });

  it('resolves benchmarkEnabled from wasm EngineSettings', async () => {
    const wasmDefault = unwrapWasmResult(
        await liteRtLm.liteRtLmWasm.EngineSettings.createDefault(
            modelAssets, liteRtLm.liteRtLmWasm.Backend.CPU));
    try {
      fillWasmEngineSettingsFromEngineConfig(
          wasmDefault, {model: '/path/to/model', backend: Backend.CPU},
          Backend.CPU, liteRtLm.liteRtLmWasm);
      expect(wasmEngineSettingsToEngineConfig(wasmDefault).benchmarkEnabled)
          .toBeFalse();
    } finally {
      wasmDefault.delete();
    }

    const wasmEnabled = unwrapWasmResult(
        await liteRtLm.liteRtLmWasm.EngineSettings.createDefault(
            modelAssets, liteRtLm.liteRtLmWasm.Backend.CPU));
    try {
      fillWasmEngineSettingsFromEngineConfig(
          wasmEnabled, {
            model: '/path/to/model',
            backend: Backend.CPU,
            benchmarkEnabled: true,
          },
          Backend.CPU, liteRtLm.liteRtLmWasm);
      expect(wasmEngineSettingsToEngineConfig(wasmEnabled).benchmarkEnabled)
          .toBeTrue();
    } finally {
      wasmEnabled.delete();
    }
  });

  it('round-trips top-level samplerBackend', async () => {
    const wasmGpu = liteRtLm.liteRtLmWasm.Backend.GPU;
    const resolvedCpu = await resolveWith(wasmGpu, Backend.GPU, {
      samplerBackend: Backend.CPU,
    });
    expect(resolvedCpu.samplerBackend).toBe(Backend.CPU);

    const resolvedGpu = await resolveWith(wasmGpu, Backend.GPU, {
      samplerBackend: Backend.GPU,
    });
    expect(resolvedGpu.samplerBackend).toBe(Backend.GPU);
  });

  it('warns when deprecated mainExecutorSettings is passed', async () => {
    const warnSpy = spyOn(console, 'warn');
    await resolveWith(
        liteRtLm.liteRtLmWasm.Backend.CPU, Backend.CPU,
        {mainExecutorSettings: {maxNumTokens: 256}} as
            unknown as Partial<
                Parameters<typeof fillWasmEngineSettingsFromEngineConfig>[1]>);
    expect(warnSpy).toHaveBeenCalledWith(
        jasmine.stringMatching(/mainExecutorSettings has been removed/));
  });
});
