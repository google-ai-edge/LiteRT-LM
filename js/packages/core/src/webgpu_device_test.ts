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

// Placeholder for internal dependency on trusted resource url

import {Conversation} from './conversation.js';
import {EmbeddingEngine} from './embedding_engine.js';
import {Engine} from './engine.js';
import {LiteRtLmError, StatusCode} from './errors.js';
import {getGlobalLiteRtLm, getGlobalLiteRtLmPromise, hasGlobalLiteRtLm, setGlobalLiteRtLm, setGlobalLiteRtLmPromise} from './global_litertlm.js';
import {LiteRtLm} from './litertlm_web.js';
import {loadLiteRtLm, unloadLiteRtLm} from './load_litertlm.js';
import {Mutex} from './mutex.js';
import {Session} from './session.js';
import {waitForWebGpuAdapter} from './testing/webgpu.js';
import {Backend, Conversation as WasmConversation, ConversationConfig as WasmConversationConfig, EmbeddingEngine as WasmEmbeddingEngine, EmbeddingEngineSettings as WasmEmbeddingEngineSettings, EmscriptenVector, Engine as WasmEngine, EngineSettings as WasmEngineSettings, KvCacheType, LiteRtLmWasm, ModelAssets as WasmModelAssets, ReadableStreamDataStream as WasmReadableStreamDataStream, SamplerParameters, Session as WasmSession, SessionConfig as WasmSessionConfig, WasmResult} from './wasm_binding_types.js';
import {maybeWrapWebGpuDeviceLostError, trackWebGpuDevice, WebGpuDeviceLostError} from './webgpu_device.js';

interface FakeGpuDeviceHandle {
  device: GPUDevice;
  lose: (reason?: GPUDeviceLostReason, message?: string) => Promise<void>;
}

function createFakeGpuDevice(): FakeGpuDeviceHandle {
  let resolveLost!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => {
    resolveLost = resolve;
  });
  const device = {
    lost,
    destroy: jasmine.createSpy<GPUDevice['destroy']>('destroy').and.callFake(
        () => {
          resolveLost({reason: 'destroyed', message: 'Device destroyed'});
        }),
  } as unknown as GPUDevice;
  return {
    device,
    lose: async (reason: GPUDeviceLostReason = 'unknown', message = 'GPU reset') => {
      resolveLost({reason, message});
      await lost;
      // Let dependent tracking `.then` handlers run.
      await Promise.resolve();
    },
  };
}

function createFakeAdapter(devices: GPUDevice[]): GPUAdapter {
  let index = 0;
  return {
    limits: {
      maxBufferSize: 1024,
      maxStorageBufferBindingSize: 1024,
      maxStorageBuffersPerShaderStage: 8,
      maxTextureDimension2D: 2048,
    },
    features: new Set<string>(),
    requestDevice: jasmine.createSpy<GPUAdapter['requestDevice']>(
                              'requestDevice')
                       .and.callFake(async () => {
                         const device = devices[index++];
                         if (!device) {
                           throw new Error('No more fake devices');
                         }
                         return device;
                       }),
  } as unknown as GPUAdapter;
}

function createMockWasmModule(options: {withCppReset?: boolean} = {}): {
  wasm: LiteRtLmWasm;
  resetSpy: jasmine.Spy<() => void>;
} {
  const webGpuState: {preinitializedDeviceId?: number} = {};
  const resetSpy = jasmine.createSpy<() => void>(
                              'resetPreinitializedWebGpuDevice')
                       .and.callFake(() => {
                         webGpuState.preinitializedDeviceId = undefined;
                       });
  const wasm = {
    setupLogging: jasmine.createSpy<() => void>('setupLogging'),
    WebGPU: webGpuState,
    ...(options.withCppReset !== false ?
            {resetPreinitializedWebGpuDevice: resetSpy} :
            {}),
  } as unknown as LiteRtLmWasm;
  return {wasm, resetSpy};
}

function createMockWasmSessionConfig(): jasmine.SpyObj<WasmSessionConfig> {
  const config = jasmine.createSpyObj<WasmSessionConfig>('WasmSessionConfig', [
    'delete',
    'getAudioModalityEnabled',
    'getVisionModalityEnabled',
    'getMutableSamplerParams',
    'getStopTokenIds',
    'getStartTokenId',
    'getNumOutputCandidates',
    'getSamplerBackend',
    'getApplyPromptTemplateInSession',
    'getUseExternalSampler',
    'getMaxOutputTokens',
    'getSpeculativeDecodingConfig',
  ]);
  config.getAudioModalityEnabled.and.returnValue(false);
  config.getVisionModalityEnabled.and.returnValue(false);
  const samplerParams: SamplerParameters = {
    type: () => ({value: 0}),
    k: () => 1,
    p: () => 1,
    temperature: () => 0,
    seed: () => 0,
    setType: () => {},
    setK: () => {},
    setP: () => {},
    setTemperature: () => {},
    setSeed: () => {},
  };
  config.getMutableSamplerParams.and.returnValue(samplerParams);
  const emptyStopIds: EmscriptenVector<EmscriptenVector<number>> = {
    size: () => 0,
    get: () => ({
      size: () => 0,
      get: () => 0,
      push_back: () => {},
      delete: () => {},
    }),
    push_back: () => {},
    delete: () => {},
  };
  config.getStopTokenIds.and.returnValue(emptyStopIds);
  config.getStartTokenId.and.returnValue(1);
  config.getNumOutputCandidates.and.returnValue(1);
  config.getSamplerBackend.and.returnValue({value: Backend.GPU});
  config.getApplyPromptTemplateInSession.and.returnValue(false);
  config.getUseExternalSampler.and.returnValue(false);
  config.getMaxOutputTokens.and.returnValue(128);
  config.getSpeculativeDecodingConfig.and.returnValue(
      {mode: undefined, lenience: undefined});
  return config;
}

describe('WebGPU device loss and recovery', () => {
  describe('WebGpuDeviceLostError', () => {
    it('exposes error metadata and optional cause', () => {
      const cause = new Error('mapAsync aborted');
      const error = new WebGpuDeviceLostError(
          {reason: 'destroyed', message: 'Device was destroyed'}, {cause});

      expect(error).toBeInstanceOf(Error);
      expect(error).toBeInstanceOf(WebGpuDeviceLostError);
      expect(error.name).toBe('WebGpuDeviceLostError');
      expect(error.code).toBe('WEBGPU_DEVICE_LOST');
      expect(error.reason).toBe('destroyed');
      expect(error.message).toContain('destroyed');
      expect(error.message).toContain('Device was destroyed');
      expect(error.cause).toBe(cause);
    });

    it('formats message cleanly when info.message is empty', () => {
      const error = new WebGpuDeviceLostError({reason: 'unknown', message: ''});

      expect(error.reason).toBe('unknown');
      expect(error.message).toContain('reason: unknown');
      expect(error.message).not.toContain('():');
    });

    it('wraps an error when device.lost resolves on a subsequent task',
       async () => {
         const fake = createFakeGpuDevice();
         const original = new Error('mapAsync failed');
         setTimeout(() => {
           void fake.lose('destroyed', 'Device destroyed');
         }, 0);

         const wrapped =
             await maybeWrapWebGpuDeviceLostError(fake.device, original);

         expect(wrapped).toBeInstanceOf(WebGpuDeviceLostError);
         expect((wrapped as WebGpuDeviceLostError).reason).toBe('destroyed');
         expect((wrapped as WebGpuDeviceLostError).cause).toBe(original);
       });

    it('returns the original error when device remains alive', async () => {
      const fake = createFakeGpuDevice();
      const original = new Error('unrelated error');

      const result =
          await maybeWrapWebGpuDeviceLostError(fake.device, original);

      expect(result).toBe(original);
    });
  });

  describe('LiteRtLm WebGPU device lifecycle', () => {
    let originalOwnGpuDescriptor: PropertyDescriptor|undefined;
    let didMockNavigatorGpu = false;

    function mockNavigatorGpu(adapter: GPUAdapter|null):
        jasmine.Spy<GPU['requestAdapter']> {
      if (!didMockNavigatorGpu) {
        originalOwnGpuDescriptor =
            Object.getOwnPropertyDescriptor(navigator, 'gpu');
        didMockNavigatorGpu = true;
      }
      const requestAdapter =
          jasmine.createSpy<GPU['requestAdapter']>('requestAdapter')
              .and.resolveTo(adapter);
      Object.defineProperty(navigator, 'gpu', {
        configurable: true,
        value: {requestAdapter},
      });
      return requestAdapter;
    }

    afterEach(() => {
      if (!didMockNavigatorGpu) {
        return;
      }
      if (originalOwnGpuDescriptor) {
        Object.defineProperty(navigator, 'gpu', originalOwnGpuDescriptor);
      } else {
        delete (navigator as unknown as {gpu?: GPU}).gpu;
      }
      originalOwnGpuDescriptor = undefined;
      didMockNavigatorGpu = false;
    });

    it('reuses a live default device and deduplicates concurrent setup calls',
       async () => {
         const fake1 = createFakeGpuDevice();
         const adapter = createFakeAdapter([fake1.device]);
         const requestAdapter = mockNavigatorGpu(adapter);
         const {wasm} = createMockWasmModule();
         const liteRtLm = new LiteRtLm(wasm);

         await Promise.all([
           liteRtLm.setupDefaultWebGpuDevice(),
           liteRtLm.setupDefaultWebGpuDevice(),
         ]);
         await liteRtLm.setupDefaultWebGpuDevice();

         expect(requestAdapter).toHaveBeenCalledTimes(1);
         expect(adapter.requestDevice).toHaveBeenCalledTimes(1);
         expect(wasm.preinitializedWebGPUDevice).toBe(fake1.device);
       });

    it('recreates the default device in-place after device loss and resets cached handle',
       async () => {
         const fake1 = createFakeGpuDevice();
         const fake2 = createFakeGpuDevice();
         const adapter = createFakeAdapter([fake1.device, fake2.device]);
         mockNavigatorGpu(adapter);
         const {wasm, resetSpy} = createMockWasmModule();
         const liteRtLm = new LiteRtLm(wasm);

         await liteRtLm.setupDefaultWebGpuDevice();
         wasm.WebGPU!.preinitializedDeviceId = 1234;
         await fake1.lose('unknown', 'GPU process crashed');

         await liteRtLm.setupDefaultWebGpuDevice();

         expect(resetSpy).toHaveBeenCalledTimes(1);
         expect(wasm.WebGPU!.preinitializedDeviceId).toBeUndefined();
         expect(wasm.preinitializedWebGPUDevice).toBe(fake2.device);
       });

    it('falls back to clearing WebGPU.preinitializedDeviceId when C++ reset helper is absent',
       async () => {
         const fake1 = createFakeGpuDevice();
         const fake2 = createFakeGpuDevice();
         const adapter = createFakeAdapter([fake1.device, fake2.device]);
         mockNavigatorGpu(adapter);
         const {wasm} = createMockWasmModule({withCppReset: false});
         const liteRtLm = new LiteRtLm(wasm);

         await liteRtLm.setupDefaultWebGpuDevice();
         wasm.WebGPU!.preinitializedDeviceId = 5678;
         await fake1.lose('destroyed', 'destroyed');

         await liteRtLm.setupDefaultWebGpuDevice();

         expect(wasm.WebGPU!.preinitializedDeviceId).toBeUndefined();
         expect(wasm.preinitializedWebGPUDevice).toBe(fake2.device);
       });

    it('auto-recreates a lost managed device in ensureWebGpuDevice',
       async () => {
         const fake1 = createFakeGpuDevice();
         const fake2 = createFakeGpuDevice();
         const adapter = createFakeAdapter([fake1.device, fake2.device]);
         mockNavigatorGpu(adapter);
         const {wasm, resetSpy} = createMockWasmModule();
         const liteRtLm = new LiteRtLm(wasm);

         const first = await liteRtLm.ensureWebGpuDevice();
         expect(first).toBe(fake1.device);
         wasm.WebGPU!.preinitializedDeviceId = 42;
         await fake1.lose('unknown', 'TDR reset');

         const second = await liteRtLm.ensureWebGpuDevice();

         expect(second).toBe(fake2.device);
         expect(resetSpy).toHaveBeenCalledTimes(1);
       });

    it('throws WebGpuDeviceLostError in ensureWebGpuDevice when a custom device is lost',
       async () => {
         const custom = createFakeGpuDevice();
         const adapter = createFakeAdapter([]);
         mockNavigatorGpu(adapter);
         const {wasm} = createMockWasmModule();
         wasm.preinitializedWebGPUDevice = custom.device;
         const liteRtLm = new LiteRtLm(wasm);

         await custom.lose('destroyed', 'caller destroyed custom device');

         await expectAsync(liteRtLm.ensureWebGpuDevice())
             .toBeRejectedWithError(
                 WebGpuDeviceLostError, /caller destroyed custom device/);
       });

    it('replaces a lost custom device with a fresh default device when setupDefaultWebGpuDevice is called explicitly',
       async () => {
         const custom = createFakeGpuDevice();
         const replacement = createFakeGpuDevice();
         const adapter = createFakeAdapter([replacement.device]);
         mockNavigatorGpu(adapter);
         const {wasm, resetSpy} = createMockWasmModule();
         wasm.preinitializedWebGPUDevice = custom.device;
         wasm.WebGPU!.preinitializedDeviceId = 77;
         const liteRtLm = new LiteRtLm(wasm);

         await custom.lose('destroyed', 'caller destroyed custom device');

         await liteRtLm.setupDefaultWebGpuDevice();

         expect(resetSpy).toHaveBeenCalledTimes(1);
         expect(wasm.WebGPU!.preinitializedDeviceId).toBeUndefined();
         expect(wasm.preinitializedWebGPUDevice).toBe(replacement.device);
       });

    it('resets cached Wasm handle when caller swaps to a new custom device',
       async () => {
         const custom1 = createFakeGpuDevice();
         const custom2 = createFakeGpuDevice();
         const {wasm, resetSpy} = createMockWasmModule();
         const liteRtLm = new LiteRtLm(wasm);

         wasm.preinitializedWebGPUDevice = custom1.device;
         expect(await liteRtLm.ensureWebGpuDevice()).toBe(custom1.device);
         wasm.WebGPU!.preinitializedDeviceId = 100;
         resetSpy.calls.reset();

         wasm.preinitializedWebGPUDevice = custom2.device;
         expect(await liteRtLm.ensureWebGpuDevice()).toBe(custom2.device);
         expect(resetSpy).toHaveBeenCalledTimes(1);
         expect(wasm.WebGPU!.preinitializedDeviceId).toBeUndefined();
       });
  });

  describe('Engine device loss handling', () => {
    let hadPreviousGlobal: boolean;
    let previousGlobal: LiteRtLm|undefined;
    let previousGlobalPromise: Promise<LiteRtLm>|undefined;

    beforeEach(() => {
      hadPreviousGlobal = hasGlobalLiteRtLm();
      previousGlobal = hadPreviousGlobal ? getGlobalLiteRtLm() : undefined;
      previousGlobalPromise = getGlobalLiteRtLmPromise();
    });

    afterEach(() => {
      setGlobalLiteRtLm(hadPreviousGlobal ? previousGlobal : undefined);
      setGlobalLiteRtLmPromise(previousGlobalPromise);
    });

    function createMockWasmEngineSettings(backend: Backend):
        WasmEngineSettings {
      const emptyLoraRanks: EmscriptenVector<number> = {
        size: () => 0,
        get: () => 0,
        push_back: () => {},
        delete: () => {},
      };
      const executorSettings = {
        getBackend: () => ({value: backend}),
        setCacheDir: jasmine.createSpy<(dir: string) => void>('setCacheDir'),
        getBackendConfigCpu: () => backend === Backend.CPU ?
            {number_of_threads: 4} :
            new Error('not cpu'),
        getBackendConfigGpu: () => backend === Backend.GPU ?
            {wait_for_weight_uploads: false} :
            new Error('not gpu'),
        getBackendConfigGpuArtisan: () => backend === Backend.GPU_ARTISAN ? {
          supported_lora_ranks: emptyLoraRanks,
          kv_cache_type: {value: KvCacheType.DEFAULT},
        } :
            new Error('not gpu artisan'),
        getMaxNumTokens: () => 128,
        getMaxNumImages: () => 0,
        getActivationDataType: () => undefined,
        getSamplerBackend: () => ({value: backend}),
        getAdvancedSettings: () => ({}),
      };
      return {
        getMutableMainExecutorSettings: () => executorSettings,
        getMutableVisionExecutorSettings: () => undefined,
        getMutableAudioExecutorSettings: () => undefined,
        getVisionBackend: () => undefined,
        getAudioBackend: () => undefined,
        getMaxVisionTokensPerImage: () => undefined,
        getMinVisionTokensPerImage: () => undefined,
        isBenchmarkEnabled: () => false,
        getSpeculativeDecodingConfig: () => ({mode: undefined, lenience: undefined}),
        setParallelFileSectionLoading:
            jasmine.createSpy<(enabled: boolean) => void>(
                'setParallelFileSectionLoading'),
        setSingleThreadedExecution:
            jasmine.createSpy<(enabled: boolean) => void>(
                'setSingleThreadedExecution'),
        delete: jasmine.createSpy<() => void>('engineSettings.delete'),
      } as unknown as WasmEngineSettings;
    }

    async function createEngineWithDevice(
        backend: Backend, device?: GPUDevice): Promise<{
      engine: Engine;
      wasmEngine: jasmine.SpyObj<WasmEngine>;
      createDefaultConvConfig:
          jasmine.Spy<(engine: WasmEngine) => WasmResult<WasmConversationConfig>>;
    }> {
      const wasmSessionConfig = createMockWasmSessionConfig();
      const wasmSession = jasmine.createSpyObj<WasmSession>(
          'WasmSession', ['getSessionConfig', 'delete']);
      wasmSession.getSessionConfig.and.returnValue(wasmSessionConfig);
      const wasmEngine = jasmine.createSpyObj<WasmEngine>(
          'WasmEngine',
          ['getEngineSettings', 'createSession', 'waitUntilDone', 'delete']);
      wasmEngine.getEngineSettings.and.callFake(
          () => createMockWasmEngineSettings(backend));
      wasmEngine.createSession.and.returnValue(wasmSession);
      const wasmConvConfig = jasmine.createSpyObj<WasmConversationConfig>(
          'WasmConversationConfig', ['delete']);
      const createDefaultConvConfig =
          jasmine
              .createSpy<
                  (engine: WasmEngine) => WasmResult<WasmConversationConfig>>(
                  'createDefault')
              .and.returnValue(wasmConvConfig);
      const wasmConversation = jasmine.createSpyObj<WasmConversation>(
          'WasmConversation', ['delete']);
      const mockWasm = {
        setupLogging: jasmine.createSpy<() => void>('setupLogging'),
        preinitializedWebGPUDevice: device,
        ReadableStreamDataStream: {
          create: jasmine
                      .createSpy<() => WasmReadableStreamDataStream>(
                          'ReadableStreamDataStream.create')
                      .and.returnValue(
                          jasmine.createSpyObj<WasmReadableStreamDataStream>(
                              'WasmReadableStreamDataStream', ['delete'])),
        },
        ModelAssets: {
          createStreaming:
              jasmine
                  .createSpy<() => WasmResult<WasmModelAssets>>(
                      'ModelAssets.createStreaming')
                  .and.returnValue(jasmine.createSpyObj<WasmModelAssets>(
                      'WasmModelAssets', ['delete'])),
        },
        EngineSettings: {
          createDefault:
              jasmine
                  .createSpy<() => Promise<WasmResult<WasmEngineSettings>>>(
                      'EngineSettings.createDefault')
                  .and.callFake(
                      async () => createMockWasmEngineSettings(backend)),
        },
        Engine: {
          createEngine:
              jasmine
                  .createSpy<() => Promise<WasmResult<WasmEngine>>>(
                      'Engine.createEngine')
                  .and.resolveTo(wasmEngine),
          createLegacyEngine:
              jasmine
                  .createSpy<() => Promise<WasmResult<WasmEngine>>>(
                      'Engine.createLegacyEngine')
                  .and.resolveTo(wasmEngine),
        },
        SessionConfig: {
          createDefault: () => wasmSessionConfig,
        },
        ConversationConfig: {
          createDefault: createDefaultConvConfig,
        },
        Conversation: {
          create: jasmine
                      .createSpy<() => Promise<WasmResult<WasmConversation>>>(
                          'Conversation.create')
                      .and.resolveTo(wasmConversation),
        },
      } as unknown as LiteRtLmWasm;
      const liteRtLm = new LiteRtLm(mockWasm);
      setGlobalLiteRtLm(liteRtLm);
      setGlobalLiteRtLmPromise(Promise.resolve(liteRtLm));

      const engine = await Engine.create({
        model: new Blob(['dummy']),
        backend,
      });
      return {engine, wasmEngine, createDefaultConvConfig};
    }

    it('rejects createSession and createConversation with WebGpuDeviceLostError after device loss while allowing close',
       async () => {
         const fake = createFakeGpuDevice();
         const {engine, wasmEngine, createDefaultConvConfig} =
             await createEngineWithDevice(Backend.GPU_ARTISAN, fake.device);

         await fake.lose('destroyed', 'GPU lost');

         await expectAsync(engine.createSession())
             .toBeRejectedWithError(WebGpuDeviceLostError, /GPU lost/);
         await expectAsync(engine.createConversation())
             .toBeRejectedWithError(WebGpuDeviceLostError, /GPU lost/);
         expect(wasmEngine.createSession).not.toHaveBeenCalled();
         expect(createDefaultConvConfig).not.toHaveBeenCalled();

         await expectAsync(engine.close()).toBeResolved();
         expect(wasmEngine.delete).toHaveBeenCalledTimes(1);
       });

    it('does not affect CPU engines when a WebGPU device is lost', async () => {
      const fake = createFakeGpuDevice();
      trackWebGpuDevice(fake.device);
      const {engine} = await createEngineWithDevice(Backend.CPU, fake.device);

      await fake.lose('destroyed', 'GPU lost');

      await expectAsync(engine.createSession()).toBeResolved();
      await expectAsync(engine.createConversation()).toBeResolved();
      await expectAsync(engine.close()).toBeResolved();
    });

    it('releases the executor mutex before waiting for device.lost on createSession error',
       async () => {
         const fake = createFakeGpuDevice();
         const {engine, wasmEngine} =
             await createEngineWithDevice(Backend.GPU_ARTISAN, fake.device);

         const unrelatedError =
             new LiteRtLmError('session failed', StatusCode.INTERNAL);
         wasmEngine.createSession.and.returnValue(unrelatedError);

         let createSessionSettled = false;
         const failingSession = engine.createSession().catch((e) => {
           createSessionSettled = true;
           return e;
         });

         // A concurrent createConversation uses the same executor mutex and
         // must complete immediately while failingSession is still awaiting
         // the 50 ms device.lost wrap window.
         const conv = await engine.createConversation();
         expect(createSessionSettled).toBeFalse();
         expect(await failingSession).toBe(unrelatedError);

         await expectAsync(conv.close()).toBeResolved();
         await expectAsync(engine.close()).toBeResolved();
       });
  });

  describe('Conversation device loss handling', () => {
    let mockWasmConversation: jasmine.SpyObj<WasmConversation>;
    let mockWasmEngine: jasmine.SpyObj<WasmEngine>;
    let mutexes: {executor: Mutex};

    beforeEach(() => {
      mockWasmConversation = jasmine.createSpyObj<WasmConversation>(
          'WasmConversation', [
            'sendMessage',
            'sendMessageAsync',
            'getHistory',
            'getTokenCount',
            'getBenchmarkInfo',
            'cancelProcess',
            'delete',
            'clone',
          ]);
      mockWasmConversation.getHistory.and.returnValue('[]');
      mockWasmConversation.getTokenCount.and.returnValue(5);
      mockWasmConversation.getBenchmarkInfo.and.returnValue({
        initTimeInSecond: 0.5,
        lastPrefillTokensPerSecond: 1,
        lastPrefillTokenCount: 2,
        lastDecodeTokensPerSecond: 3,
        lastDecodeTokenCount: 4,
        timeToFirstTokenInSecond: 0.1,
        initToFirstTokenTimeInSecond: 0.2,
        maxNumTokens: 128,
        mtpRounds: 0,
        mtpDraftedTokens: 0,
        mtpAcceptedTokens: 0,
        mtpEmittedTokens: 0,
        plainDecodeSteps: 1,
      });
      mockWasmEngine = jasmine.createSpyObj<WasmEngine>(
          'WasmEngine', ['waitUntilDone']);
      mockWasmEngine.waitUntilDone.and.resolveTo(undefined);
      mutexes = {executor: new Mutex()};
    });

    it('rejects sendMessage, sendMessageStream, and clone after device loss while allowing cleanup and reads',
       async () => {
         const fake = createFakeGpuDevice();
         trackWebGpuDevice(fake.device);
         const conversation = new Conversation(
             mockWasmConversation, mockWasmEngine, mutexes, 0, undefined,
             fake.device);

         await fake.lose('unknown', 'driver crashed');

         await expectAsync(conversation.sendMessage('hi'))
             .toBeRejectedWithError(WebGpuDeviceLostError, /driver crashed/);
         await expectAsync(conversation.clone())
             .toBeRejectedWithError(WebGpuDeviceLostError, /driver crashed/);
         const reader = conversation.sendMessageStream('hi').getReader();
         await expectAsync(reader.read())
             .toBeRejectedWithError(WebGpuDeviceLostError, /driver crashed/);
         expect(mockWasmConversation.sendMessage).not.toHaveBeenCalled();
         expect(mockWasmConversation.sendMessageAsync).not.toHaveBeenCalled();
         expect(mockWasmConversation.clone).not.toHaveBeenCalled();

         // Cleanup and CPU-only accessors remain usable.
         expect(await conversation.getHistory()).toEqual([]);
         expect(await conversation.getTokenCount()).toBe(5);
         expect((await conversation.getBenchmarkInfo()).lastDecodeTokenCount)
             .toBe(4);
         conversation.cancel();
         expect(mockWasmConversation.cancelProcess).toHaveBeenCalledTimes(1);
         await expectAsync(conversation.close()).toBeResolved();
         expect(mockWasmConversation.delete).toHaveBeenCalledTimes(1);
       });

    it('wraps mid-flight sendMessage and streaming errors in WebGpuDeviceLostError when device is lost',
       async () => {
         const fake = createFakeGpuDevice();
         trackWebGpuDevice(fake.device);
         const conversation = new Conversation(
             mockWasmConversation, mockWasmEngine, mutexes, 0, undefined,
             fake.device);

         const lowLevelError =
             new LiteRtLmError('mapAsync failed', StatusCode.INTERNAL);
         mockWasmConversation.sendMessage.and.callFake(async () => {
           await fake.lose('destroyed', 'mid-turn destroy');
           return lowLevelError;
         });

         let caught: unknown;
         try {
           await conversation.sendMessage('hi');
         } catch (e) {
           caught = e;
         }
         expect(caught).toBeInstanceOf(WebGpuDeviceLostError);
         expect((caught as WebGpuDeviceLostError).cause).toBe(lowLevelError);

         // Streaming callback error during device loss is also wrapped.
         const fake2 = createFakeGpuDevice();
         trackWebGpuDevice(fake2.device);
         const streamingConv = new Conversation(
             mockWasmConversation, mockWasmEngine, mutexes, 0, undefined,
             fake2.device);
         mockWasmConversation.sendMessageAsync.and.callFake(
             async (_json, _blobs, callback) => {
               await fake2.lose('unknown', 'mid-stream loss');
               callback(
                   null, true,
                   new LiteRtLmError(
                       'Internal error: ReadBufferDataJs failed',
                       StatusCode.INTERNAL));
             });

         let streamErr: unknown;
         try {
           const reader = streamingConv.sendMessageStream('hi').getReader();
           await reader.read();
         } catch (e) {
           streamErr = e;
         }
         expect(streamErr).toBeInstanceOf(WebGpuDeviceLostError);
         expect((streamErr as WebGpuDeviceLostError).reason).toBe('unknown');
         expect(((streamErr as WebGpuDeviceLostError).cause as Error).message)
             .toContain('ReadBufferDataJs failed');
       });

    it('propagates WebGPU device tracking to cloned conversations and preserves unrelated errors on live devices',
       async () => {
         const fake = createFakeGpuDevice();
         trackWebGpuDevice(fake.device);
         const conversation = new Conversation(
             mockWasmConversation, mockWasmEngine, mutexes, 0, undefined,
             fake.device);

         const unrelatedError =
             new LiteRtLmError('invalid prompt', StatusCode.INVALID_ARGUMENT);
         mockWasmConversation.sendMessage.and.resolveTo(unrelatedError);
         await expectAsync(conversation.sendMessage('bad'))
             .toBeRejectedWith(unrelatedError);

         const clonedWasm = jasmine.createSpyObj<WasmConversation>(
             'WasmConversation', ['sendMessage', 'delete']);
         mockWasmConversation.clone.and.returnValue(clonedWasm);
         const cloned = await conversation.clone();

         await fake.lose('destroyed', 'lost after clone');

         await expectAsync(cloned.sendMessage('hi'))
             .toBeRejectedWithError(WebGpuDeviceLostError, /lost after clone/);
         expect(clonedWasm.sendMessage).not.toHaveBeenCalled();
         await expectAsync(cloned.close()).toBeResolved();
       });

    it('releases the executor mutex before waiting for device.lost on sendMessage error',
       async () => {
         const fake = createFakeGpuDevice();
         trackWebGpuDevice(fake.device);
         const conversation = new Conversation(
             mockWasmConversation, mockWasmEngine, mutexes, 0, undefined,
             fake.device);

         const unrelatedError =
             new LiteRtLmError('invalid prompt', StatusCode.INVALID_ARGUMENT);
         let markSendMessageCalled!: () => void;
         const sendMessageCalled = new Promise<void>((resolve) => {
           markSendMessageCalled = resolve;
         });
         mockWasmConversation.sendMessage.and.callFake(async () => {
           markSendMessageCalled();
           return unrelatedError;
         });

         let sendSettled = false;
         const failingSend = conversation.sendMessage('bad').catch((e) => {
           sendSettled = true;
           return e;
         });

         // Wait until sendMessage has acquired the mutex and invoked Wasm so
         // the second caller actually contends with the error path.
         await sendMessageCalled;
         await mutexes.executor.acquireAndRun(() => {});
         // Flush microtasks so that if failingSend had only released the mutex
         // after finishing its 50 ms wait, sendSettled would already be true.
         await new Promise<void>((resolve) => {
           setTimeout(resolve, 0);
         });
         expect(sendSettled).toBeFalse();
         expect(await failingSend).toBe(unrelatedError);
       });

    it('does not wrap closed or cancelled errors as WebGpuDeviceLostError',
       async () => {
         const fake = createFakeGpuDevice();
         trackWebGpuDevice(fake.device);
         const conversation = new Conversation(
             mockWasmConversation, mockWasmEngine, mutexes, 0, undefined,
             fake.device);

         // Hold the executor mutex so sendMessage queues behind it, then cancel
         // and lose the device before releasing the mutex.
         let releaseMutex!: () => void;
         const blocker = mutexes.executor.acquireAndRun(
             () => new Promise<void>((resolve) => {
               releaseMutex = resolve;
             }));

         const sendPromise = conversation.sendMessage('hi');
         // Allow serializeMessage to complete and sendMessage to wait on mutex.
         await Promise.resolve();
         await Promise.resolve();
         conversation.cancel();
         await fake.lose('destroyed', 'lost while queued');
         releaseMutex();
         await blocker;

         let caught: unknown;
         try {
           await sendPromise;
         } catch (e) {
           caught = e;
         }
         expect(caught).toBeInstanceOf(LiteRtLmError);
         expect((caught as LiteRtLmError).code).toBe(StatusCode.CANCELLED);
         expect(caught).not.toBeInstanceOf(WebGpuDeviceLostError);
         expect(mockWasmConversation.sendMessage).not.toHaveBeenCalled();
       });
  });

  describe('Session device loss handling', () => {
    let mockWasmSession: jasmine.SpyObj<WasmSession>;
    let mutexes: {executor: Mutex};

    beforeEach(() => {
      const mockConfig = createMockWasmSessionConfig();
      mockWasmSession = jasmine.createSpyObj<WasmSession>('WasmSession', [
        'getSessionConfig',
        'runPrefill',
        'runDecode',
        'cancelProcess',
        'delete',
        'clone',
      ]);
      mockWasmSession.getSessionConfig.and.returnValue(mockConfig);
      mutexes = {executor: new Mutex()};
    });

    it('rejects runPrefill, runDecode, and clone with WebGpuDeviceLostError after device loss while allowing delete',
       async () => {
         const fake = createFakeGpuDevice();
         trackWebGpuDevice(fake.device);
         const session = new Session(mockWasmSession, mutexes, fake.device);

         await fake.lose('destroyed', 'session GPU lost');

         await expectAsync(session.runPrefill(['hi']))
             .toBeRejectedWithError(WebGpuDeviceLostError, /session GPU lost/);
         await expectAsync(session.runDecode())
             .toBeRejectedWithError(WebGpuDeviceLostError, /session GPU lost/);
         await expectAsync(session.clone())
             .toBeRejectedWithError(WebGpuDeviceLostError, /session GPU lost/);
         expect(mockWasmSession.runPrefill).not.toHaveBeenCalled();
         expect(mockWasmSession.runDecode).not.toHaveBeenCalled();
         expect(mockWasmSession.clone).not.toHaveBeenCalled();

         session.cancel();
         expect(mockWasmSession.cancelProcess).toHaveBeenCalledTimes(1);
         await expectAsync(session.close()).toBeResolved();
         expect(mockWasmSession.delete).toHaveBeenCalledTimes(1);
       });

    it('wraps mid-flight errors and propagates device tracking to cloned sessions',
       async () => {
         const fake = createFakeGpuDevice();
         trackWebGpuDevice(fake.device);
         const session = new Session(mockWasmSession, mutexes, fake.device);

         const unrelated =
             new LiteRtLmError('bad input', StatusCode.INVALID_ARGUMENT);
         mockWasmSession.runPrefill.and.resolveTo(unrelated);
         await expectAsync(session.runPrefill(['bad']))
             .toBeRejectedWith(unrelated);

         const clonedWasm = jasmine.createSpyObj<WasmSession>(
             'WasmSession', ['getSessionConfig', 'runDecode', 'delete']);
         clonedWasm.getSessionConfig.and.returnValue(
             createMockWasmSessionConfig());
         mockWasmSession.clone.and.returnValue(clonedWasm);
         const cloned = await session.clone();

         const underlying = new LiteRtLmError(
             'decode failed on lost device', StatusCode.INTERNAL);
         clonedWasm.runDecode.and.callFake(async () => {
           await fake.lose('unknown', 'lost during decode');
           return underlying;
         });

         let caught: unknown;
         try {
           await cloned.runDecode();
         } catch (e) {
           caught = e;
         }
         expect(caught).toBeInstanceOf(WebGpuDeviceLostError);
         expect((caught as WebGpuDeviceLostError).cause).toBe(underlying);
       });

    it('releases the executor mutex before waiting for device.lost on runPrefill error',
       async () => {
         const fake = createFakeGpuDevice();
         trackWebGpuDevice(fake.device);
         const session = new Session(mockWasmSession, mutexes, fake.device);

         const unrelated =
             new LiteRtLmError('bad input', StatusCode.INVALID_ARGUMENT);
         mockWasmSession.runPrefill.and.resolveTo(unrelated);

         let prefillSettled = false;
         const failingPrefill = session.runPrefill(['bad']).catch((e) => {
           prefillSettled = true;
           return e;
         });

         const ranWhileWaiting = await mutexes.executor.acquireAndRun(
             () => !prefillSettled);
         expect(ranWhileWaiting).toBeTrue();
         expect(await failingPrefill).toBe(unrelated);
       });
  });

  describe('EmbeddingEngine device loss handling', () => {
    let hadPreviousGlobal: boolean;
    let previousGlobal: LiteRtLm|undefined;
    let previousGlobalPromise: Promise<LiteRtLm>|undefined;

    beforeEach(() => {
      hadPreviousGlobal = hasGlobalLiteRtLm();
      previousGlobal = hadPreviousGlobal ? getGlobalLiteRtLm() : undefined;
      previousGlobalPromise = getGlobalLiteRtLmPromise();
    });

    afterEach(() => {
      setGlobalLiteRtLm(hadPreviousGlobal ? previousGlobal : undefined);
      setGlobalLiteRtLmPromise(previousGlobalPromise);
    });

    async function createEmbeddingEngineWithDevice(device?: GPUDevice):
        Promise<{
          engine: EmbeddingEngine;
          wasmEngine: jasmine.SpyObj<WasmEmbeddingEngine>;
        }> {
      const backend = device ? Backend.GPU : Backend.CPU;
      const wasmEngine = jasmine.createSpyObj<WasmEmbeddingEngine>(
          'WasmEmbeddingEngine',
          ['computeEmbedding', 'computeEmbeddingBatch', 'delete']);
      const wasmSettings = {
        getMutableMainExecutorSettings: () => ({
          getBackend: () => ({value: backend}),
          setCacheDir: jasmine.createSpy<(dir: string) => void>('setCacheDir'),
        }),
        setMaxInputLength:
            jasmine.createSpy<(len: number) => void>('setMaxInputLength'),
        setMinInputLength:
            jasmine.createSpy<(len: number) => void>('setMinInputLength'),
        delete: jasmine.createSpy<() => void>('embeddingSettings.delete'),
      } as unknown as WasmEmbeddingEngineSettings;
      const mockWasm = {
        setupLogging: jasmine.createSpy<() => void>('setupLogging'),
        preinitializedWebGPUDevice: device,
        ReadableStreamDataStream: {
          create: jasmine
                      .createSpy<() => WasmReadableStreamDataStream>(
                          'ReadableStreamDataStream.create')
                      .and.returnValue(
                          jasmine.createSpyObj<WasmReadableStreamDataStream>(
                              'WasmReadableStreamDataStream', ['delete'])),
        },
        ModelAssets: {
          createStreaming:
              jasmine
                  .createSpy<() => WasmResult<WasmModelAssets>>(
                      'ModelAssets.createStreaming')
                  .and.returnValue(jasmine.createSpyObj<WasmModelAssets>(
                      'WasmModelAssets', ['delete'])),
        },
        EmbeddingEngineSettings: {
          createDefaultMultimodal:
              jasmine
                  .createSpy<() => WasmResult<WasmEmbeddingEngineSettings>>(
                      'EmbeddingEngineSettings.createDefaultMultimodal')
                  .and.returnValue(wasmSettings),
        },
        EmbeddingEngine: {
          createEngine:
              jasmine
                  .createSpy<() => Promise<WasmResult<WasmEmbeddingEngine>>>(
                      'EmbeddingEngine.createEngine')
                  .and.resolveTo(wasmEngine),
        },
      } as unknown as LiteRtLmWasm;
      const liteRtLm = new LiteRtLm(mockWasm);
      setGlobalLiteRtLm(liteRtLm);
      setGlobalLiteRtLmPromise(Promise.resolve(liteRtLm));

      const engine = await EmbeddingEngine.create({
        model: new Blob(['dummy']),
        backend,
      });
      return {engine, wasmEngine};
    }

    it('rejects computeEmbedding and computeEmbeddingBatch after device loss while allowing close',
       async () => {
         const fake = createFakeGpuDevice();
         const {engine, wasmEngine} =
             await createEmbeddingEngineWithDevice(fake.device);

         await fake.lose('destroyed', 'embedding GPU lost');

         await expectAsync(engine.computeEmbedding('hello'))
             .toBeRejectedWithError(
                 WebGpuDeviceLostError, /embedding GPU lost/);
         await expectAsync(engine.computeEmbeddingBatch(['hello']))
             .toBeRejectedWithError(
                 WebGpuDeviceLostError, /embedding GPU lost/);
         expect(wasmEngine.computeEmbedding).not.toHaveBeenCalled();
         expect(wasmEngine.computeEmbeddingBatch).not.toHaveBeenCalled();

         await expectAsync(engine.close()).toBeResolved();
         expect(wasmEngine.delete).toHaveBeenCalledTimes(1);
       });

    it('wraps mid-flight errors when device is lost and preserves unrelated errors on live devices',
       async () => {
         const fake = createFakeGpuDevice();
         const {engine, wasmEngine} =
             await createEmbeddingEngineWithDevice(fake.device);

         const unrelated =
             new LiteRtLmError('overflow', StatusCode.INVALID_ARGUMENT);
         wasmEngine.computeEmbedding.and.resolveTo(unrelated);
         await expectAsync(engine.computeEmbedding('hello'))
             .toBeRejectedWith(unrelated);

         const underlying =
             new LiteRtLmError('buffer map failed', StatusCode.INTERNAL);
         wasmEngine.computeEmbeddingBatch.and.callFake(async () => {
           await fake.lose('unknown', 'lost during batch');
           return underlying;
         });

         let caught: unknown;
         try {
           await engine.computeEmbeddingBatch(['hello']);
         } catch (e) {
           caught = e;
         }
         expect(caught).toBeInstanceOf(WebGpuDeviceLostError);
         expect((caught as WebGpuDeviceLostError).cause).toBe(underlying);
         await expectAsync(engine.close()).toBeResolved();
       });

    it('releases the engine mutex before waiting for device.lost on computeEmbedding error',
       async () => {
         const fake = createFakeGpuDevice();
         const {engine, wasmEngine} =
             await createEmbeddingEngineWithDevice(fake.device);

         const unrelated =
             new LiteRtLmError('overflow', StatusCode.INVALID_ARGUMENT);
         const okEmbedding: EmscriptenVector<number> = {
           size: () => 1,
           get: () => 0.5,
           push_back: () => {},
           delete: () => {},
         };
         let callCount = 0;
         let firstSettled = false;
         let secondRanBeforeFirstSettled = false;
         wasmEngine.computeEmbedding.and.callFake(async () => {
           callCount++;
           if (callCount === 1) {
             return unrelated;
           }
           secondRanBeforeFirstSettled = !firstSettled;
           return {
             embedding: okEmbedding,
             inputLength: 1,
             truncatedLength: 0,
             numChunks: 1,
           };
         });

         const first = engine.computeEmbedding('bad').catch((e) => {
           firstSettled = true;
           return e;
         });
         const second = await engine.computeEmbedding('good');

         expect(second.embedding).toEqual([0.5]);
         expect(secondRanBeforeFirstSettled).toBeTrue();
         expect(await first).toBe(unrelated);
         await expectAsync(engine.close()).toBeResolved();
       });
  });

  describe('real WebGPU end-to-end recovery', () => {
    const GPU_ARTISAN_MODEL_PATH = '/models/gemma3-1b-hw.litertlm';

    async function servesLiteRtLmFile(path: string): Promise<boolean> {
      try {
        const response = await fetch(path);
        if (!response.ok || !response.body) {
          return false;
        }
        const reader = response.body.getReader();
        const {value} = await reader.read();
        await reader.cancel();
        return new TextDecoder().decode(value?.subarray(0, 8)) === 'LITERTLM';
      } catch {
        return false;
      }
    }

    it('surfaces WebGpuDeviceLostError on stale engines and recovers in-place on Engine.create without reloading Wasm',
       async () => {
         if (!(await servesLiteRtLmFile(GPU_ARTISAN_MODEL_PATH)) ||
             !(await waitForWebGpuAdapter())) {
           pending('GPU model or hardware WebGPU adapter not available.');
           return;
         }

         unloadLiteRtLm();
         const liteRtLm = await loadLiteRtLm('/wasm');
         const wasm = liteRtLm.liteRtLmWasm;

         const engine1 = await Engine.create({
           model: GPU_ARTISAN_MODEL_PATH,
           maxNumTokens: 128,
         });
         let engine1Deleted = false;
         let conv1Deleted = false;
         try {
           const device1 = wasm.preinitializedWebGPUDevice!;
           const deviceId1 = wasm.WebGPU?.preinitializedDeviceId;
           expect(device1).toBeDefined();
           expect(deviceId1).toBeDefined();

           const conv1 = await engine1.createConversation({
             sessionConfig: {maxOutputTokens: 8},
           });
           try {
             const resp1 = await conv1.sendMessage('Hi');
             expect(resp1.content).toBeDefined();

             // Simulate WebGPU device loss after the turn completes.
             device1.destroy();
             const lostInfo = await device1.lost;
             expect(lostInfo.reason).toBe('destroyed');
             // Allow device.lost tracking callback to settle.
             await Promise.resolve();

             // GPU operations on existing engine/conversation surface
             // WebGpuDeviceLostError without touching the dead device.
             await expectAsync(conv1.sendMessage('Hello again'))
                 .toBeRejectedWithError(WebGpuDeviceLostError);
             await expectAsync(conv1.sendMessageStream('Hello again')
                                   .getReader()
                                   .read())
                 .toBeRejectedWithError(WebGpuDeviceLostError);
             await expectAsync(engine1.createConversation())
                 .toBeRejectedWithError(WebGpuDeviceLostError);
             await expectAsync(engine1.createSession())
                 .toBeRejectedWithError(WebGpuDeviceLostError);

             // History and cleanup still work after device loss.
             expect((await conv1.getHistory()).length).toBeGreaterThan(0);
             await conv1.close();
             conv1Deleted = true;
           } finally {
             if (!conv1Deleted) {
               await conv1.close();
             }
           }

           // Recreate an engine on the SAME Wasm module (no unload/reload)
           // while engine1 is still alive, verifying refcount safety and
           // device isolation.
           const engine2 = await Engine.create({
             model: GPU_ARTISAN_MODEL_PATH,
             maxNumTokens: 128,
           });
           try {
             const device2 = wasm.preinitializedWebGPUDevice!;
             const deviceId2 = wasm.WebGPU?.preinitializedDeviceId;
             expect(device2).toBeDefined();
             expect(device2).not.toBe(device1);
             expect(deviceId2).toBeDefined();
             expect(deviceId2).not.toBe(deviceId1);

             // Stale engine1 remains bound to lost device1 and still errors.
             await expectAsync(engine1.createConversation())
                 .toBeRejectedWithError(WebGpuDeviceLostError);

             // Closing stale engine1 after device2 creation succeeds cleanly.
             await engine1.close();
             engine1Deleted = true;

             // New engine2 runs inference cleanly on device2.
             const conv2 = await engine2.createConversation({
               sessionConfig: {maxOutputTokens: 8},
             });
             try {
               const resp2 = await conv2.sendMessage('Hi');
               expect(resp2.content).toBeDefined();
             } finally {
               await conv2.close();
             }
           } finally {
             await engine2.close();
           }
         } finally {
           if (!engine1Deleted) {
             await engine1.close();
           }
         }
       },
       120_000);

    it('surfaces WebGpuDeviceLostError on mid-stream device loss and recovers in-place without reloading Wasm',
       async () => {
         if (!(await servesLiteRtLmFile(GPU_ARTISAN_MODEL_PATH)) ||
             !(await waitForWebGpuAdapter())) {
           pending('GPU model or hardware WebGPU adapter not available.');
           return;
         }

         unloadLiteRtLm();
         const liteRtLm = await loadLiteRtLm('/wasm');
         const wasm = liteRtLm.liteRtLmWasm;

         const engine1 = await Engine.create({
           model: GPU_ARTISAN_MODEL_PATH,
           maxNumTokens: 128,
         });
         let engine1Deleted = false;
         try {
           const device1 = wasm.preinitializedWebGPUDevice!;
           const deviceId1 = wasm.WebGPU?.preinitializedDeviceId;
           expect(device1).toBeDefined();
           expect(deviceId1).toBeDefined();

           const conv1 = await engine1.createConversation({
             sessionConfig: {maxOutputTokens: 32},
           });
           try {
             const reader =
                 conv1
                     .sendMessageStream(
                         'Write a numbered list from 1 to 20 with words.')
                     .getReader();
             let streamError: unknown;
             let destroyedMidStream = false;
             try {
               while (true) {
                 const {done} = await reader.read();
                 if (done) {
                   break;
                 }
                 if (!destroyedMidStream) {
                   destroyedMidStream = true;
                   device1.destroy();
                 }
               }
             } catch (e) {
               streamError = e;
             }

             expect(destroyedMidStream).toBeTrue();
             // Wait for device.lost in case the stream finished right before
             // destroy() took effect, otherwise verify WebGpuDeviceLostError.
             const lostInfo = await device1.lost;
             expect(lostInfo.reason).toBe('destroyed');
             await Promise.resolve();
             if (streamError !== undefined) {
               expect(streamError).toBeInstanceOf(WebGpuDeviceLostError);
               expect((streamError as WebGpuDeviceLostError).reason)
                   .toBe('destroyed');
             }

             // Subsequent operations on engine1/conv1 must reject cleanly
             // without deadlocking.
             await expectAsync(conv1.sendMessage('After mid-stream loss'))
                 .toBeRejectedWithError(WebGpuDeviceLostError);
             await expectAsync(engine1.createConversation())
                 .toBeRejectedWithError(WebGpuDeviceLostError);
           } finally {
             await conv1.close();
           }

           await engine1.close();
           engine1Deleted = true;

           // Recover in-place on the same Wasm module.
           const engine2 = await Engine.create({
             model: GPU_ARTISAN_MODEL_PATH,
             maxNumTokens: 128,
           });
           try {
             expect(wasm.preinitializedWebGPUDevice).toBeDefined();
             expect(wasm.preinitializedWebGPUDevice).not.toBe(device1);
             expect(wasm.WebGPU?.preinitializedDeviceId).not.toBe(deviceId1);

             const conv2 = await engine2.createConversation({
               sessionConfig: {maxOutputTokens: 8},
             });
             try {
               const resp2 = await conv2.sendMessage('Hi');
               expect(resp2.content).toBeDefined();
             } finally {
               await conv2.close();
             }
           } finally {
             await engine2.close();
           }
         } finally {
           if (!engine1Deleted) {
             await engine1.close();
           }
         }
       },
       120_000);
  });
});
