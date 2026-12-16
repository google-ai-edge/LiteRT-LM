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

import {Conversation, resolveThinkingConfigForWasm} from './conversation.js';
import {Message, SendMessageOptions, ThinkingConfig} from './conversation_config.js';
import {Engine} from './engine.js';
import {LiteRtLmError, StatusCode} from './errors.js';
import {Mutex} from './mutex.js';
import {AutoToolChat, ToolWithImplementation} from './orchestration/auto_tool_chat.js';
import {ConversationFake, EngineFake} from './testing/fakes.js';
import {Backend, Conversation as WasmConversation, Engine as WasmEngine} from './wasm_binding_types.js';

describe('ThinkingConfig', () => {
  describe('resolveThinkingConfigForWasm', () => {
    it('returns undefined when thinkingConfig is omitted', () => {
      expect(resolveThinkingConfigForWasm(undefined)).toBeUndefined();
    });

    it('applies defaults enableThinking=true and thinkingTokenBudget=-1', () => {
      expect(resolveThinkingConfigForWasm({})).toEqual({
        enableThinking: true,
        thinkingTokenBudget: -1,
      });
      expect(resolveThinkingConfigForWasm({enableThinking: false})).toEqual({
        enableThinking: false,
        thinkingTokenBudget: -1,
      });
      expect(resolveThinkingConfigForWasm({thinkingTokenBudget: 256}))
          .toEqual({
            enableThinking: true,
            thinkingTokenBudget: 256,
          });
      expect(resolveThinkingConfigForWasm({
        enableThinking: true,
        thinkingTokenBudget: 0,
      })).toEqual({
        enableThinking: true,
        thinkingTokenBudget: 0,
      });
      expect(resolveThinkingConfigForWasm({
        enableThinking: false,
        thinkingTokenBudget: 0,
      })).toEqual({
        enableThinking: false,
        thinkingTokenBudget: 0,
      });
    });

    it('rejects invalid thinkingTokenBudget values with INVALID_ARGUMENT',
       () => {
         const invalidBudgets = [
           -2,
           -100,
           1.5,
           NaN,
           Infinity,
           -Infinity,
           2147483648,
           '256' as unknown as number,
         ];
         for (const budget of invalidBudgets) {
           let caught: unknown;
           try {
             resolveThinkingConfigForWasm({thinkingTokenBudget: budget});
           } catch (e) {
             caught = e;
           }
           expect(caught)
               .withContext(`budget=${String(budget)}`)
               .toBeInstanceOf(LiteRtLmError);
           expect((caught as LiteRtLmError).code)
               .withContext(`budget=${String(budget)}`)
               .toBe(StatusCode.INVALID_ARGUMENT);
         }
       });

    it('rejects non-boolean enableThinking or non-object thinkingConfig with INVALID_ARGUMENT',
       () => {
         for (const bad of [
                null as unknown as ThinkingConfig,
                [] as unknown as ThinkingConfig,
                'true' as unknown as ThinkingConfig,
                {enableThinking: 'yes' as unknown as boolean},
         ]) {
           let caught: unknown;
           try {
             resolveThinkingConfigForWasm(bad);
           } catch (e) {
             caught = e;
           }
           expect(caught).toBeInstanceOf(LiteRtLmError);
           expect((caught as LiteRtLmError).code)
               .toBe(StatusCode.INVALID_ARGUMENT);
         }
       });
  });

  describe('Engine.createConversation', () => {
    let createCustomSpy: jasmine.Spy;
    let createDefaultSpy: jasmine.Spy;
    let sessionConfigCreateSpy: jasmine.Spy;
    let mockWasmConversation: jasmine.SpyObj<WasmConversation>;
    let mockWasmEngine: jasmine.SpyObj<WasmEngine>;

    function createTestEngine(): Engine {
      const mockSessionConfig = {
        delete: jasmine.createSpy('sessionConfig.delete'),
        setVisionModalityEnabled: jasmine.createSpy('setVisionModalityEnabled'),
        setAudioModalityEnabled: jasmine.createSpy('setAudioModalityEnabled'),
        setMaxOutputTokens: jasmine.createSpy('setMaxOutputTokens'),
        getMutableSamplerParams: jasmine.createSpy('getMutableSamplerParams'),
      };
      const mockConversationConfig = {
        delete: jasmine.createSpy('conversationConfig.delete'),
      };
      sessionConfigCreateSpy = jasmine.createSpy('SessionConfig.createDefault')
                                   .and.returnValue(mockSessionConfig);
      createCustomSpy = jasmine.createSpy('createCustom')
                            .and.returnValue(mockConversationConfig);
      createDefaultSpy = jasmine.createSpy('createDefault')
                             .and.returnValue(mockConversationConfig);
      mockWasmConversation = jasmine.createSpyObj('WasmConversation', [
        'sendMessage',
        'sendMessageAsync',
        'delete',
      ]);
      mockWasmEngine = jasmine.createSpyObj('WasmEngine', ['waitUntilDone']);
      mockWasmEngine.waitUntilDone.and.resolveTo();
      const mockWasm = {
        SessionConfig: {createDefault: sessionConfigCreateSpy},
        ConversationConfig: {
          createCustom: createCustomSpy,
          createDefault: createDefaultSpy,
        },
        Conversation: {
          create: jasmine.createSpy('Conversation.create')
                      .and.resolveTo(mockWasmConversation),
        },
      };
      return Object.assign(Object.create(Engine.prototype), {
        wasm: mockWasm,
        engine: mockWasmEngine,
        isClosed: false,
        deleteCallback: jasmine.createSpy('deleteCallback'),
        settings: {backend: Backend.CPU},
        mutexes: {executor: new Mutex()},
      }) as Engine;
    }

    it('forwards undefined when thinkingConfig is omitted', async () => {
      const engine = createTestEngine();

      await engine.createConversation({});

      expect(createCustomSpy)
          .toHaveBeenCalledWith(
              mockWasmEngine, jasmine.anything(), undefined, undefined,
              undefined, '', undefined);
    });

    it('forwards normalized ThinkingConfig with defaults and explicit overrides',
       async () => {
         const engine = createTestEngine();

         await engine.createConversation({thinkingConfig: {}});
         expect(createCustomSpy)
             .toHaveBeenCalledWith(
                 mockWasmEngine, jasmine.anything(), undefined, undefined,
                 undefined, '', {enableThinking: true, thinkingTokenBudget: -1});

         createCustomSpy.calls.reset();
         await engine.createConversation({
           thinkingConfig: {enableThinking: false},
         });
         expect(createCustomSpy)
             .toHaveBeenCalledWith(
                 mockWasmEngine, jasmine.anything(), undefined, undefined,
                 undefined, '',
                 {enableThinking: false, thinkingTokenBudget: -1});

         createCustomSpy.calls.reset();
         await engine.createConversation({
           thinkingConfig: {thinkingTokenBudget: 128},
         });
         expect(createCustomSpy)
             .toHaveBeenCalledWith(
                 mockWasmEngine, jasmine.anything(), undefined, undefined,
                 undefined, '',
                 {enableThinking: true, thinkingTokenBudget: 128});
       });

    it('rejects invalid thinkingConfig before allocating Wasm SessionConfig',
       async () => {
         const engine = createTestEngine();

         await expectAsync(engine.createConversation({
           thinkingConfig: {thinkingTokenBudget: -2},
         })).toBeRejectedWith(jasmine.objectContaining({
           code: StatusCode.INVALID_ARGUMENT,
         }));
         expect(sessionConfigCreateSpy).not.toHaveBeenCalled();
         expect(createCustomSpy).not.toHaveBeenCalled();
       });
  });

  describe('Conversation per-turn SendMessageOptions', () => {
    let mockWasmConversation: jasmine.SpyObj<WasmConversation>;
    let mockWasmEngine: jasmine.SpyObj<WasmEngine>;
    let mockMutexes: {executor: Mutex};

    beforeEach(() => {
      mockWasmConversation = jasmine.createSpyObj('WasmConversation', [
        'sendMessage',
        'sendMessageAsync',
        'cancelProcess',
        'delete',
      ]);
      mockWasmEngine = jasmine.createSpyObj('WasmEngine', ['waitUntilDone']);
      mockWasmEngine.waitUntilDone.and.resolveTo();
      mockMutexes = {executor: new Mutex()};
    });

    it('forwards per-turn thinkingConfig in sendMessage, sendMessageStream, and sendMessageStreaming',
       async () => {
         const conversation = new Conversation(
             mockWasmConversation, mockWasmEngine, mockMutexes);
         mockWasmConversation.sendMessage.and.resolveTo(
             JSON.stringify({role: 'assistant', content: 'ok'}));

         await conversation.sendMessage('hi', {
           thinkingConfig: {enableThinking: false},
         });
         expect(mockWasmConversation.sendMessage)
             .toHaveBeenCalledOnceWith(
                 JSON.stringify({role: 'user', content: 'hi'}), [], 0,
                 {enableThinking: false, thinkingTokenBudget: -1});

         mockWasmConversation.sendMessageAsync.and.callFake(
             (_json, _blobs, callback) => {
               callback(
                   JSON.stringify({role: 'assistant', content: 'chunk'}), false,
                   null);
               callback(
                   JSON.stringify({
                     role: 'assistant',
                     finish_reason: 'stop',
                     executor_stats: null,
                   }),
                   true, null);
               return Promise.resolve();
             });

         const chunks: Message[] = [];
         for await (const chunk of conversation.sendMessageStream('stream', {
           thinkingConfig: {thinkingTokenBudget: 32},
         })) {
           chunks.push(chunk);
         }
         expect(chunks[0].content).toBe('chunk');
         expect(mockWasmConversation.sendMessageAsync)
             .toHaveBeenCalledOnceWith(
                 JSON.stringify({role: 'user', content: 'stream'}), [],
                 jasmine.any(Function), 0,
                 {enableThinking: true, thinkingTokenBudget: 32});

         mockWasmConversation.sendMessageAsync.calls.reset();
         const legacyChunks: Message[] = [];
         for await (const chunk of conversation.sendMessageStreaming('legacy', {
           thinkingConfig: {enableThinking: true, thinkingTokenBudget: 0},
         })) {
           legacyChunks.push(chunk);
         }
         expect(legacyChunks[0].content).toBe('chunk');
         expect(mockWasmConversation.sendMessageAsync)
             .toHaveBeenCalledOnceWith(
                 JSON.stringify({role: 'user', content: 'legacy'}), [],
                 jasmine.any(Function), 0,
                 {enableThinking: true, thinkingTokenBudget: 0});
       });

    it('forwards per-turn thinkingConfig across multi-round automatic tool calling',
       async () => {
         const tool: ToolWithImplementation = {
           name: 'lookup',
           execute: async () => ({value: 42}),
         };
         const conversation = new Conversation(
             mockWasmConversation, mockWasmEngine, mockMutexes, 0, {
               tools: new Map([['lookup', tool]]),
               automaticToolCalling: true,
             });
         const expectedThinking = {
           enableThinking: true,
           thinkingTokenBudget: 64,
         };

         const syncResponses = [
           JSON.stringify({
             role: 'assistant',
             tool_calls: [{
               type: 'function',
               function: {name: 'lookup', arguments: {}},
             }],
           }),
           JSON.stringify({role: 'assistant', content: '42'}),
         ];
         mockWasmConversation.sendMessage.and.callFake(
             async () => syncResponses.shift()!);

         const syncRes = await conversation.sendMessage('run', {
           thinkingConfig: {thinkingTokenBudget: 64},
         });
         expect(syncRes.content).toBe('42');
         expect(mockWasmConversation.sendMessage).toHaveBeenCalledTimes(2);
         expect(mockWasmConversation.sendMessage.calls.argsFor(0)[3])
             .toEqual(expectedThinking);
         expect(mockWasmConversation.sendMessage.calls.argsFor(1)[3])
             .toEqual(expectedThinking);

         let round = 0;
         mockWasmConversation.sendMessageAsync.and.callFake(
             (_json, _blobs, callback) => {
               round++;
               if (round === 1) {
                 callback(
                     JSON.stringify({
                       role: 'assistant',
                       tool_calls: [{
                         type: 'function',
                         function: {name: 'lookup', arguments: {}},
                       }],
                     }),
                     false, null);
               } else {
                 callback(
                     JSON.stringify({role: 'assistant', content: '42'}), false,
                     null);
               }
               callback(
                   JSON.stringify({
                     role: 'assistant',
                     finish_reason: 'stop',
                     executor_stats: null,
                   }),
                   true, null);
               return Promise.resolve();
             });

         const streamChunks: Message[] = [];
         for await (const chunk of conversation.sendMessageStream('run', {
           thinkingConfig: {thinkingTokenBudget: 64},
         })) {
           streamChunks.push(chunk);
         }
         expect(streamChunks[0].content).toBe('42');
         expect(mockWasmConversation.sendMessageAsync).toHaveBeenCalledTimes(2);
         expect(mockWasmConversation.sendMessageAsync.calls.argsFor(0)[4])
             .toEqual(expectedThinking);
         expect(mockWasmConversation.sendMessageAsync.calls.argsFor(1)[4])
             .toEqual(expectedThinking);
       });

    it('rejects invalid per-turn thinkingConfig without leaving conversation busy',
       async () => {
         const conversation = new Conversation(
             mockWasmConversation, mockWasmEngine, mockMutexes);
         mockWasmConversation.sendMessage.and.resolveTo(
             JSON.stringify({role: 'assistant', content: 'ok'}));

         await expectAsync(conversation.sendMessage('bad', {
           thinkingConfig: {thinkingTokenBudget: -2},
         })).toBeRejectedWith(jasmine.objectContaining({
           code: StatusCode.INVALID_ARGUMENT,
         }));

         let streamError: unknown;
         try {
           conversation.sendMessageStream('bad', {
             thinkingConfig: {thinkingTokenBudget: 1.5},
           });
         } catch (e) {
           streamError = e;
         }
         expect(streamError).toBeInstanceOf(LiteRtLmError);
         expect((streamError as LiteRtLmError).code)
             .toBe(StatusCode.INVALID_ARGUMENT);
         expect(mockWasmConversation.sendMessage).not.toHaveBeenCalled();
         expect(mockWasmConversation.sendMessageAsync).not.toHaveBeenCalled();

         // Conversation remains usable after rejected validation.
         const res = await conversation.sendMessage('good');
         expect(res.content).toBe('ok');
       });
  });

  describe('AutoToolChat per-turn SendMessageOptions', () => {
    it('forwards options to underlying Conversation across tool rounds',
       async () => {
         const fakeEngine = new EngineFake({model: 'fake'}) as unknown as
             EngineFake & Engine;
         const chat = new AutoToolChat({
           engine: fakeEngine,
           tools: [{name: 'ping', execute: async () => ({pong: true})}],
         });
         const options: SendMessageOptions = {
           thinkingConfig: {enableThinking: true, thinkingTokenBudget: 100},
         };

         const convFake: ConversationFake = fakeEngine.cachedConversation;
         convFake.queueResponse({
           role: 'assistant',
           tool_calls: [{
             type: 'function',
             function: {name: 'ping', arguments: {}},
           }],
         });
         convFake.queueResponse({role: 'assistant', content: 'pong'});

         const reply = await chat.sendMessage('ping?', options);
         expect(reply.content).toBe('pong');
         expect(convFake.sendOptionsHistory).toEqual([options, options]);
       });
  });
});
