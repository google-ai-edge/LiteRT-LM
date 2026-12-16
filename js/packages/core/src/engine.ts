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

import {Cleanup} from './cleanup.js';
import {Conversation, ConversationToolOptions, resolveThinkingConfigForWasm, withoutEndOfTurnFields} from './conversation.js';
import {ConversationConfig, FunctionTool, Message, MessageLike, Preface} from './conversation_config.js';
import {attachAsyncDispose} from './disposable.js';
import {runExclusiveEngineCreation} from './engine_creation.js';
import {EngineConfig, fillWasmEngineSettingsFromEngineConfig, ResolvedEngineConfig, wasmEngineSettingsToEngineConfig} from './engine_config.js';
import type {LiteRtLm} from './litertlm_web.js';
import {getOrLoadGlobalLiteRtLm} from './load_litertlm.js';
import {EngineModelInput, resolveModelInput} from './model_input.js';
import {Mutex} from './mutex.js';
import {Session} from './session.js';
import {SessionConfig, sessionConfigToWasmSessionConfig} from './session_config.js';
import {withModelAssets} from './stream_utils.js';
import {normalizeTools} from './tool_calling.js';
import {Backend, Conversation as WasmConversation, ConversationConfig as WasmConversationConfig, Engine as WasmEngine, LiteRtLmWasm, SessionConfig as WasmSessionConfig, unwrapWasmResult, WasmResult} from './wasm_binding_types.js';
import {assertWebGpuDeviceAlive, maybeWrapWebGpuDeviceLostError, usesWebGpuBackend} from './webgpu_device.js';

const CLOSED_MESSAGE = 'Engine is closed.';

/**
 * LiteRT-LM Engine
 */
export class Engine {
  readonly settings: ResolvedEngineConfig;
  private isClosed = false;
  private readonly webGpuDevice?: GPUDevice;
  private mutexes = {
    executor: new Mutex(),
  };

  private constructor(
      private readonly wasm: LiteRtLmWasm,
      private readonly engine: WasmEngine,
      modelSource: EngineConfig['model'],
      private readonly deleteCallback: () => void,
      webGpuDevice?: GPUDevice,
  ) {
    const wasmEngineSettings = engine.getEngineSettings();
    const settingsWithoutModel =
        wasmEngineSettingsToEngineConfig(wasmEngineSettings, wasm);
    this.settings = {
      ...settingsWithoutModel,
      model: modelSource,
    };
    wasmEngineSettings.delete();
    const usesGpu = usesWebGpuBackend(this.settings.backend) ||
        usesWebGpuBackend(this.settings.samplerBackend) ||
        usesWebGpuBackend(this.settings.visionBackend) ||
        usesWebGpuBackend(this.settings.audioBackend);
    this.webGpuDevice = usesGpu ? webGpuDevice : undefined;
  }

  static async create(engineConfig: EngineConfig, inputPromptAsHint = ''):
      Promise<Engine> {
    engineConfig.signal?.throwIfAborted();
    // Resolve a hf:// URI, which chooses the file before anything is
    // downloaded, outside the engine creation mutex: it makes network requests
    // but doesn't use Wasm, so it shouldn't hold up other engines.
    const [litertlm, model] = await Promise.all([
      getOrLoadGlobalLiteRtLm(),
      resolveModelInput(
          engineConfig.model, engineConfig.backend, engineConfig.signal),
    ]);
    engineConfig.signal?.throwIfAborted();
    let webGpuDevice: GPUDevice|undefined;
    try {
      return await runExclusiveEngineCreation(
          litertlm.liteRtLmWasm,
          () => Engine.createExclusive(
              litertlm, engineConfig, model, inputPromptAsHint, (device) => {
                webGpuDevice = device;
              }));
    } catch (e) {
      // Report an abort as such, rather than as the read error it causes.
      engineConfig.signal?.throwIfAborted();
      throw await maybeWrapWebGpuDeviceLostError(webGpuDevice, e);
    }
  }

  /**
   * Creates the engine. Must only be called while holding the engine creation
   * mutex (see `runExclusiveEngineCreation`).
   */
  private static async createExclusive(
      litertlm: LiteRtLm, engineSettings: EngineConfig,
      model: EngineModelInput, inputPromptAsHint: string,
      onWebGpuDevice: (device: GPUDevice) => void): Promise<Engine> {
    engineSettings.signal?.throwIfAborted();
    const wasm = litertlm.liteRtLmWasm;
    // Default to GPU if not specified.
    const backend = engineSettings.backend ?? Backend.GPU;
    engineSettings = {...engineSettings, backend};

    const samplerBackend = engineSettings.samplerBackend;
    const visionBackend = engineSettings.visionBackend;
    const audioBackend = engineSettings.audioBackend;
    const webGpuDeviceOptions = {
      identifyGpuWithWebGl: engineSettings.identifyGpuWithWebGl,
    };
    let webGpuDevice: GPUDevice|undefined;
    if (usesWebGpuBackend(backend) || usesWebGpuBackend(samplerBackend) ||
        usesWebGpuBackend(visionBackend) || usesWebGpuBackend(audioBackend)) {
      webGpuDevice = await litertlm.ensureWebGpuDevice(webGpuDeviceOptions);
      onWebGpuDevice(webGpuDevice);
    }

    const cleanup = new Cleanup();

    try {
      // Creating the engine reads the model, so it runs while the model's
      // cache lock is held.
      const engine = await withModelAssets(
          model.model, wasm, cleanup, engineSettings,
          async ({modelAssets, cleanupModelAssets}) => {
            if (model.huggingFace && backend !== Backend.GPU) {
              // EngineSettings.createDefault() only inspects the header for
              // TF_LITE_ARTISAN_TEXT_DECODER when backend is GPU. Probe with
              // GPU first (reading only the header with preserve_stream=true)
              // so explicit Backend.CPU / Backend.GPU_ARTISAN mismatches are
              // caught before downloading weights.
              const probe = unwrapWasmResult(
                  await wasm.EngineSettings.createDefault(
                      modelAssets, {value: Backend.GPU}));
              let probedBackend: Backend;
              try {
                probedBackend = probe.getMutableMainExecutorSettings()
                                    .getBackend()
                                    .value;
              } finally {
                probe.delete();
              }
              if (probedBackend === Backend.GPU_ARTISAN) {
                model.checkBackend(Backend.GPU_ARTISAN);
              } else if (backend === Backend.GPU_ARTISAN) {
                model.checkBackend(undefined);
              }
            }
            const wasmEngineSettingsResult =
                visionBackend === undefined && audioBackend === undefined ?
                await wasm.EngineSettings.createDefault(
                    modelAssets, {value: backend}) :
                await wasm.EngineSettings.createDefaultMultimodal(
                    modelAssets, {value: backend},
                    visionBackend === undefined ? undefined :
                                                  {value: visionBackend},
                    audioBackend === undefined ? undefined :
                                                 {value: audioBackend});
            // Delete our copy of the ModelAssets object (not the underlying
            // file).
            cleanupModelAssets();
            const wasmEngineSettings =
                unwrapWasmResult(wasmEngineSettingsResult);

            const cleanupWasmEngineSettings = cleanup.add(() => {
              wasmEngineSettings.delete();
            });

            const resolvedBackend = wasmEngineSettings
                                        .getMutableMainExecutorSettings()
                                        .getBackend()
                                        .value;
            model.checkBackend(resolvedBackend);
            if (!webGpuDevice && usesWebGpuBackend(resolvedBackend)) {
              webGpuDevice =
                  await litertlm.ensureWebGpuDevice(webGpuDeviceOptions);
              onWebGpuDevice(webGpuDevice);
            }

            fillWasmEngineSettingsFromEngineConfig(
                wasmEngineSettings, engineSettings, resolvedBackend, wasm);
            wasmEngineSettings.setParallelFileSectionLoading(false);
            wasmEngineSettings.setSingleThreadedExecution(true);

            const wasmEngine = resolvedBackend === Backend.GPU_ARTISAN ?
                unwrapWasmResult(await wasm.Engine.createLegacyEngine(
                    wasmEngineSettings, inputPromptAsHint)) :
                unwrapWasmResult(await wasm.Engine.createEngine(
                    wasmEngineSettings, inputPromptAsHint));
            cleanupWasmEngineSettings();

            cleanup.add(() => {
              wasmEngine.delete();
            });
            return wasmEngine;
          });
      engineSettings.signal?.throwIfAborted();
      return new Engine(
          wasm, engine, engineSettings.model, () => cleanup.run(),
          webGpuDevice);
    } catch (e) {
      cleanup.run();
      throw e;
    }
  }

  /**
   * Returns `sessionConfig` with modalities supported by this engine enabled
   * unless they were explicitly configured.
   */
  private withDefaultModalities(sessionConfig: SessionConfig): SessionConfig {
    const result = {...sessionConfig};
    if (this.settings.visionBackend !== undefined &&
        result.visionModalityEnabled === undefined) {
      result.visionModalityEnabled = true;
    }
    if (this.settings.audioBackend !== undefined &&
        result.audioModalityEnabled === undefined) {
      result.audioModalityEnabled = true;
    }
    return result;
  }

  async createSession(sessionConfig: SessionConfig = {}): Promise<Session> {
    if (this.isClosed) {
      throw new Error(CLOSED_MESSAGE);
    }
    assertWebGpuDeviceAlive(this.webGpuDevice);
    let shouldWrapDeviceLoss = false;
    try {
      return await this.mutexes.executor.acquireAndRun(() => {
        if (this.isClosed) {
          throw new Error(CLOSED_MESSAGE);
        }
        assertWebGpuDeviceAlive(this.webGpuDevice);
        const wasmSessionConfig = sessionConfigToWasmSessionConfig(
            this.withDefaultModalities(sessionConfig), this.wasm);
        try {
          shouldWrapDeviceLoss = true;
          const wasmSession = this.engine.createSession(wasmSessionConfig);
          return new Session(
              unwrapWasmResult(wasmSession), this.mutexes, this.webGpuDevice);
        } finally {
          wasmSessionConfig.delete();
        }
      });
    } catch (e) {
      if (shouldWrapDeviceLoss) {
        throw await maybeWrapWebGpuDeviceLostError(this.webGpuDevice, e);
      }
      throw e;
    }
  }

  async createConversation(config?: ConversationConfig): Promise<Conversation> {
    if (this.isClosed) {
      throw new Error(CLOSED_MESSAGE);
    }
    assertWebGpuDeviceAlive(this.webGpuDevice);
    if (!config &&
        (this.settings.visionBackend !== undefined ||
         this.settings.audioBackend !== undefined)) {
      // A custom config is needed to enable the vision and audio modalities.
      config = {};
    }
    let shouldWrapDeviceLoss = false;
    try {
      return await this.mutexes.executor.acquireAndRun(async () => {
        if (this.isClosed) {
          throw new Error(CLOSED_MESSAGE);
        }
        assertWebGpuDeviceAlive(this.webGpuDevice);
        let wasmConfigResult: WasmResult<WasmConversationConfig>;
        let wasmSessionConfig: WasmSessionConfig|undefined;
        let toolOptions: ConversationToolOptions|undefined;

        if (config) {
          const resolvedSessionConfig =
              resolveConversationSessionConfig(config);
          const resolvedTools = resolveConversationTools(config);
          toolOptions = resolvedTools.toolOptions;
          const preface =
              resolveConversationPreface(config, resolvedTools.declarations);
          const wasmThinkingConfig =
              resolveThinkingConfigForWasm(config.thinkingConfig);
          wasmSessionConfig = sessionConfigToWasmSessionConfig(
              this.withDefaultModalities(resolvedSessionConfig), this.wasm);
          const prefaceJson = preface ? JSON.stringify(preface) : '';
          shouldWrapDeviceLoss = true;
          wasmConfigResult = this.wasm.ConversationConfig.createCustom(
              this.engine, wasmSessionConfig, config.enableConstrainedDecoding,
              config.prefillPrefaceOnInit,
              config.filterChannelContentFromKvCache, prefaceJson,
              wasmThinkingConfig);
        } else {
          shouldWrapDeviceLoss = true;
          wasmConfigResult =
              this.wasm.ConversationConfig.createDefault(this.engine);
        }

        let wasmConversation: WasmConversation;
        try {
          const wasmConfig = unwrapWasmResult(wasmConfigResult);
          try {
            wasmConversation = unwrapWasmResult(
                await this.wasm.Conversation.create(this.engine, wasmConfig));
          } finally {
            wasmConfig.delete();
          }
        } finally {
          wasmSessionConfig?.delete();
        }

        return new Conversation(
            wasmConversation, this.engine, this.mutexes,
            this.settings.maxVisionTokensPerImage ?? 0, toolOptions,
            this.webGpuDevice);
      });
    } catch (e) {
      if (shouldWrapDeviceLoss) {
        throw await maybeWrapWebGpuDeviceLostError(this.webGpuDevice, e);
      }
      throw e;
    }
  }

  /** Closes the engine and releases its native resources. Idempotent. */
  async close(): Promise<void> {
    await this.mutexes.executor.acquireAndRun(() => {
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

attachAsyncDispose(Engine);

function resolveConversationSessionConfig(config: ConversationConfig):
    SessionConfig {
  if (config.samplerConfig !== undefined &&
      config.sessionConfig?.samplerParams !== undefined) {
    throw new Error(
        'Provide either ConversationConfig.samplerConfig or ' +
        'ConversationConfig.sessionConfig.samplerParams, not both.');
  }
  const base = config.sessionConfig ?? {};
  if (config.samplerConfig === undefined) {
    return base;
  }
  return {...base, samplerParams: config.samplerConfig};
}

function toSystemMessage(systemMessage: MessageLike): Message {
  if (typeof systemMessage === 'string') {
    return {role: 'system', content: systemMessage};
  }
  return {...withoutEndOfTurnFields(systemMessage), role: 'system'};
}

function resolveConversationTools(config: ConversationConfig): {
  declarations: FunctionTool[]|undefined;
  toolOptions: ConversationToolOptions|undefined;
} {
  if (config.tools !== undefined && config.preface?.tools !== undefined) {
    throw new Error(
        'Provide either ConversationConfig.tools or ' +
        'ConversationConfig.preface.tools, not both.');
  }
  if (config.tools === undefined && config.preface?.tools !== undefined &&
      config.automaticToolCalling === true) {
    throw new Error(
        'ConversationConfig.automaticToolCalling requires tools to be ' +
        'provided via ConversationConfig.tools, not ' +
        'ConversationConfig.preface.tools.');
  }
  if (config.tools === undefined) {
    return {declarations: undefined, toolOptions: undefined};
  }
  const automaticToolCalling = config.automaticToolCalling ?? true;
  const {declarations, executableTools} =
      normalizeTools(config.tools, automaticToolCalling);
  return {
    declarations: declarations.length > 0 ? declarations : undefined,
    toolOptions: automaticToolCalling ? {
      tools: executableTools,
      automaticToolCalling: true,
    } :
                                        undefined,
  };
}

function resolveConversationPreface(
    config: ConversationConfig,
    toolDeclarations?: FunctionTool[]): Preface|undefined {
  if (config.initialMessages !== undefined &&
      config.preface?.messages !== undefined) {
    throw new Error(
        'Provide either ConversationConfig.initialMessages or ' +
        'ConversationConfig.preface.messages, not both.');
  }
  const systemMessage = config.systemMessage !== undefined ?
      toSystemMessage(config.systemMessage) :
      undefined;
  const rawMessages = config.initialMessages ?? config.preface?.messages;
  const cleanedMessages = rawMessages?.map(withoutEndOfTurnFields);

  if (systemMessage !== undefined &&
      cleanedMessages?.[0]?.role === 'system') {
    throw new Error(
        'Provide ConversationConfig.systemMessage or a leading system ' +
        'message in initialMessages/preface.messages, not both.');
  }

  const messages = systemMessage !== undefined ?
      (cleanedMessages ? [systemMessage, ...cleanedMessages] :
                         [systemMessage]) :
      cleanedMessages;

  if (!config.preface && messages === undefined &&
      toolDeclarations === undefined) {
    return undefined;
  }
  return {
    ...config.preface,
    ...(messages !== undefined ? {messages} : {}),
    ...(toolDeclarations !== undefined ? {tools: toolDeclarations} : {}),
  };
}

