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
 *
 * @fileoverview Smoke tests for the `@litert-lm/core` package.
 *
 * These tests only use the public API of `@litert-lm/core`, and they load the
 * Wasm files that ship with it. In open source, they run against the packed
 * npm tarball before it is published to make sure its JavaScript and Wasm
 * files are compatible (see
 * https://github.com/google-ai-edge/LiteRT-LM/issues/4051).
 *
 * They only use the CPU backend so that they can run without a GPU.
 */

import {ActivationDataType, Backend, type BenchmarkInfo, type ConversationConfig, type EmbeddingEngineConfig, type EmbeddingEngineSettings, Engine, type EngineConfig, type EngineSettings, LiteRtLm, LiteRtLmError, loadLiteRtLm, type ResolvedEngineConfig, type ResolvedEngineSettings, Responses, type SendMessageOptions, StatusCode, type ThinkingConfig, type ToolWithImplementation, unloadLiteRtLm, type WebMcpTool} from '@litert-lm/core';
// Placeholder for internal dependency on trusted resource url

const TEST_MODEL_PATH = '/testdata/test_lm.litertlm';

describe('@litert-lm/core package', () => {
  let liteRtLm: LiteRtLm;

  beforeAll(async () => {
    unloadLiteRtLm();
    liteRtLm = await loadLiteRtLm('/wasm');
  }, 300_000);

  afterAll(() => {
    unloadLiteRtLm();
  });

  it('loads the Wasm module', () => {
    expect(liteRtLm).toBeDefined();
    expect(liteRtLm.liteRtLmWasm).toBeDefined();
  });

  it('reaches the model parser when the model is invalid', async () => {
    // The JavaScript and Wasm must agree on the shape of the Wasm API to get
    // this far. A mismatch fails earlier with an unrelated error, such as a
    // TypeError.
    const invalidModel = new Blob([new Uint8Array(1024)]);
    let error: unknown;
    try {
      const engine =
          await Engine.create({model: invalidModel, backend: Backend.CPU});
      await engine.close();
    } catch (e) {
      error = e;
    }
    expect(error).toBeDefined();
    expect(String(error)).toMatch(/magic number/i);
  });

  describe('with a small model on CPU', () => {
    let engine: Engine;

    beforeAll(async () => {
      const config: EngineConfig = {
        model: TEST_MODEL_PATH,
        backend: Backend.CPU,
        activationDataType: ActivationDataType.FLOAT32,
        maxNumTokens: 128,
        benchmarkEnabled: true,
      };
      // Deprecated aliases remain assignable to the renamed *Config types.
      const legacyConfig: EngineSettings = config;
      const embeddingConfig: EmbeddingEngineConfig = {model: TEST_MODEL_PATH};
      const legacyEmbeddingConfig: EmbeddingEngineSettings = embeddingConfig;
      expect(legacyEmbeddingConfig.model).toBe(TEST_MODEL_PATH);
      engine = await Engine.create(legacyConfig);
    }, 300_000);

    afterAll(async () => {
      await engine?.close();
    });

    it('creates an Engine with the requested settings', () => {
      expect(engine).toBeDefined();
      const resolved: ResolvedEngineConfig = engine.settings;
      const legacyResolved: ResolvedEngineSettings = resolved;
      expect(legacyResolved.backend).toBe(Backend.CPU);
      expect(engine.settings.benchmarkEnabled).toBeTrue();
      expect(engine.settings.activationDataType)
          .toBe(ActivationDataType.FLOAT32);
      expect(engine.settings.maxNumTokens).toBe(128);
    });

    it('runs prefill and decode in a Session', async () => {
      const session = await engine.createSession();
      try {
        await session.runPrefill(['Hello']);
        const responses = await session.runDecode();
        try {
          expect(responses).toBeInstanceOf(Responses);
          const texts = responses.getTexts();
          expect(texts.length).toBeGreaterThan(0);
          expect(texts[0].length).toBeGreaterThan(0);
        } finally {
          responses.close();
        }
      } finally {
        await session.close();
      }
    });

    it('closes Session and Responses idempotently', async () => {
      const session = await engine.createSession();
      try {
        await session.runPrefill(['Hello']);
        const responses = await session.runDecode();
        responses.close();
        responses.close();
      } finally {
        await session.close();
        await session.close();
      }
    });

    it('reports initTimeInSecond and maxNumTokens in BenchmarkInfo',
       async () => {
         const conversation = await engine.createConversation(
             {sessionConfig: {maxOutputTokens: 4}});
         try {
           await conversation.sendMessage('Hello');
           const info: BenchmarkInfo = await conversation.getBenchmarkInfo();
           expect(info.initTimeInSecond).toBeGreaterThan(0);
           expect(info.initToFirstTokenTimeInSecond)
               .toBeGreaterThan(info.initTimeInSecond);
           expect(info.maxNumTokens).toBe(128);
           expect(info.lastPrefillTokenCount).toBeGreaterThan(0);
           expect(info.lastDecodeTokenCount).toBeGreaterThan(0);
         } finally {
           await conversation.close();
         }
       });

    it('rejects getBenchmarkInfo when benchmarking is not enabled',
       async () => {
         const noBenchmarkEngine = await Engine.create({
           model: TEST_MODEL_PATH,
           backend: Backend.CPU,
           activationDataType: ActivationDataType.FLOAT32,
           maxNumTokens: 128,
         });
         try {
           expect(noBenchmarkEngine.settings.benchmarkEnabled).toBeFalse();
           const conversation = await noBenchmarkEngine.createConversation();
           try {
             let caught: unknown;
             try {
               await conversation.getBenchmarkInfo();
             } catch (e) {
               caught = e;
             }
             expect(caught).toBeInstanceOf(LiteRtLmError);
             expect((caught as LiteRtLmError).message)
                 .toMatch(/Benchmark is not enabled/);
             expect(Object.values(StatusCode))
                 .toContain((caught as LiteRtLmError).code);
           } finally {
             await conversation.close();
           }
         } finally {
           await noBenchmarkEngine.close();
         }
       },
       300_000);

    it('renders preface and messages into strings without mutating history',
       async () => {
         const conversation = await engine.createConversation(
             {systemMessage: 'You are concise.'});
         try {
           const preface = await conversation.renderPrefaceIntoString();
           expect(preface).toContain('You are concise.');

           const rendered =
               await conversation.renderMessageIntoString('Hello world');
           expect(rendered).toContain('Hello world');
           expect(await conversation.getHistory()).toEqual([]);
         } finally {
           await conversation.close();
         }
       });

    it('accepts tools and automaticToolCalling options in ConversationConfig',
       async () => {
         const tool: ToolWithImplementation = {
           name: 'get_weather',
           description: 'Gets weather for a city.',
           parameters: {
             type: 'object',
             properties: {city: {type: 'string'}},
             required: ['city'],
           },
           execute: async () => ({temperature: 72}),
         };
         const mcpTool: WebMcpTool = {
           name: 'lookup_time',
           inputSchema: {type: 'object', properties: {}},
           execute: async () => ({time: '12:00'}),
         };
         const config: ConversationConfig = {
           tools: [tool, mcpTool],
           automaticToolCalling: true,
         };
         const conversation = await engine.createConversation(config);
         try {
           expect(conversation).toBeDefined();
         } finally {
           await conversation.close();
         }
       });

    it('accepts ThinkingConfig in ConversationConfig and per-turn SendMessageOptions',
       async () => {
         const defaultThinking: ThinkingConfig = {
           enableThinking: true,
           thinkingTokenBudget: 16,
         };
         const conversation = await engine.createConversation({
           sessionConfig: {maxOutputTokens: 4},
           thinkingConfig: defaultThinking,
         });
         try {
           const turnOptions: SendMessageOptions = {
             thinkingConfig: {enableThinking: false},
           };
           const response = await conversation.sendMessage('Hello', turnOptions);
           expect(response.role).toBe('assistant');

           const chunks = [];
           for await (const chunk of conversation.sendMessageStream('Again', {
             thinkingConfig: {enableThinking: true, thinkingTokenBudget: 8},
           })) {
             chunks.push(chunk);
           }
           expect(chunks.length).toBeGreaterThan(0);

           await expectAsync(conversation.sendMessage('Bad budget', {
             thinkingConfig: {thinkingTokenBudget: -2},
           })).toBeRejectedWith(jasmine.objectContaining({
             code: StatusCode.INVALID_ARGUMENT,
           }));
         } finally {
           await conversation.close();
         }

         await expectAsync(engine.createConversation({
           thinkingConfig: {thinkingTokenBudget: -2},
         })).toBeRejectedWith(jasmine.objectContaining({
           code: StatusCode.INVALID_ARGUMENT,
         }));
       });
  });
});
