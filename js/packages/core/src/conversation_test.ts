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
import {ExecutorStats, Message, Tool, ToolResponsePart, ToolWithImplementation, WebMcpTool} from './conversation_config.js';
import {Engine} from './engine.js';
import {LiteRtLmError, StatusCode} from './errors.js';
import {loadLiteRtLm, unloadLiteRtLm} from './load_litertlm.js';
import {Mutex} from './mutex.js';
import {SamplerParameters} from './session_config.js';
import {waitForWebGpuAdapter} from './testing/webgpu.js';
import {DEFAULT_RECURRING_TOOL_CALL_LIMIT} from './tool_calling.js';
import {JsonObject} from './types.js';
import {Backend, BenchmarkInfo, Conversation as WasmConversation, Engine as WasmEngine, SamplerType, unwrapWasmResult, WasmError} from './wasm_binding_types.js';

const EXECUTOR_STATS: ExecutorStats = {
  module_name: 'LLM',
  metrics: {plain_steps: 1, mtp_rounds: 3},
  latencies_us: {plain_step_time: 51234},
  substats: [],
};

describe('Conversation', () => {
  let mockWasmConversation: jasmine.SpyObj<WasmConversation>;
  let mockWasmEngine: jasmine.SpyObj<WasmEngine>;
  let mockMutexes: {executor: Mutex};

  beforeEach(() => {
    mockWasmConversation = jasmine.createSpyObj('WasmConversation', [
      'sendMessage', 'sendMessageAsync', 'getHistory', 'getTokenCount',
      'renderMessageIntoString', 'renderPrefaceIntoString', 'getBenchmarkInfo',
      'cancelProcess', 'delete', 'clone'
    ]);

    mockWasmEngine = jasmine.createSpyObj('WasmEngine', ['waitUntilDone']);
    mockWasmEngine.waitUntilDone.and.returnValue(Promise.resolve());

    mockMutexes = {executor: new Mutex()};
  });
  it('forwards regular messages properly', async () => {
    const conversation =
        new Conversation(mockWasmConversation, mockWasmEngine, mockMutexes);

    mockWasmConversation.sendMessage.and.returnValue(
        Promise.resolve(JSON.stringify({role: 'assistant', content: 'hello'})));

    const response = await conversation.sendMessage('hi');

    expect(response.content).toBe('hello');
    expect(mockWasmConversation.sendMessage)
        .toHaveBeenCalledWith(
            JSON.stringify({role: 'user', content: 'hi'}), [], 0, undefined);
  });

  it('closes idempotently', async () => {
    const conversation =
        new Conversation(mockWasmConversation, mockWasmEngine, mockMutexes);

    await conversation.close();
    await conversation.close();

    expect(mockWasmConversation.delete).toHaveBeenCalledTimes(1);
  });

  it('supports Symbol.asyncDispose when available', async () => {
    if (!Symbol.asyncDispose) {
      pending('Symbol.asyncDispose not supported');
      return;
    }
    const conversation =
        new Conversation(mockWasmConversation, mockWasmEngine, mockMutexes);

    await conversation[Symbol.asyncDispose]();
    expect(mockWasmConversation.delete).toHaveBeenCalledTimes(1);
  });

  it('rejects operations and no-ops cancel() after close()', async () => {
    const conversation =
        new Conversation(mockWasmConversation, mockWasmEngine, mockMutexes);

    await conversation.close();

    conversation.cancel();
    expect(mockWasmConversation.cancelProcess).not.toHaveBeenCalled();
    const blob = new Blob([new Uint8Array([1, 2, 3])]);
    const arrayBufferSpy = spyOn(blob, 'arrayBuffer').and.callThrough();
    await expectAsync(conversation.sendMessage({
      role: 'user',
      content: [{type: 'image', data: blob}],
    })).toBeRejectedWithError('Conversation is closed.');
    expect(arrayBufferSpy).not.toHaveBeenCalled();
    expect(() => conversation.sendMessageStream('hi'))
        .toThrowError('Conversation is closed.');
    await expectAsync(conversation.getHistory())
        .toBeRejectedWithError('Conversation is closed.');
    await expectAsync(conversation.getTokenCount())
        .toBeRejectedWithError('Conversation is closed.');
    await expectAsync(conversation.getBenchmarkInfo())
        .toBeRejectedWithError('Conversation is closed.');
    await expectAsync(conversation.clone())
        .toBeRejectedWithError('Conversation is closed.');
    expect(mockWasmConversation.sendMessage).not.toHaveBeenCalled();
    expect(mockWasmConversation.getHistory).not.toHaveBeenCalled();
    expect(mockWasmConversation.getTokenCount).not.toHaveBeenCalled();
    expect(mockWasmConversation.getBenchmarkInfo).not.toHaveBeenCalled();
    expect(mockWasmConversation.clone).not.toHaveBeenCalled();
  });

  it('rejects sendMessage if closed while serializing a Blob', async () => {
    const conversation =
        new Conversation(mockWasmConversation, mockWasmEngine, mockMutexes);
    let resolveArrayBuffer!: (buffer: ArrayBuffer) => void;
    const slowBlob = new Blob([new Uint8Array([1, 2, 3])]);
    spyOn(slowBlob, 'arrayBuffer')
        .and.returnValue(new Promise<ArrayBuffer>(resolve => {
          resolveArrayBuffer = resolve;
        }));

    const sendPromise = conversation.sendMessage({
      role: 'user',
      content: [{type: 'image', data: slowBlob}],
    });
    await conversation.close();
    resolveArrayBuffer(new Uint8Array([1, 2, 3]).buffer);

    await expectAsync(sendPromise)
        .toBeRejectedWithError('Conversation is closed.');
    expect(mockWasmConversation.sendMessage).not.toHaveBeenCalled();
  });

  it('errors sendMessageStream if closed while serializing a Blob',
     async () => {
       const conversation =
           new Conversation(mockWasmConversation, mockWasmEngine, mockMutexes);
       let resolveArrayBuffer!: (buffer: ArrayBuffer) => void;
       const slowBlob = new Blob([new Uint8Array([1, 2, 3])]);
       spyOn(slowBlob, 'arrayBuffer')
           .and.returnValue(new Promise<ArrayBuffer>(resolve => {
             resolveArrayBuffer = resolve;
           }));

       const reader = conversation
                          .sendMessageStream({
                            role: 'user',
                            content: [{type: 'image', data: slowBlob}],
                          })
                          .getReader();
       await conversation.close();
       resolveArrayBuffer(new Uint8Array([1, 2, 3]).buffer);

       await expectAsync(reader.read())
           .toBeRejectedWithError('Conversation is closed.');
       expect(mockWasmConversation.sendMessageAsync).not.toHaveBeenCalled();
     });

  it('forwards renderMessageIntoString and renderPrefaceIntoString with optional extraContext',
     async () => {
       const conversation =
           new Conversation(mockWasmConversation, mockWasmEngine, mockMutexes);
       mockWasmConversation.renderMessageIntoString.and.returnValue(
           '<start_of_turn>user\nhi<end_of_turn>');
       mockWasmConversation.renderPrefaceIntoString.and.returnValue(
           '<start_of_turn>system\nbe brief<end_of_turn>');

       const renderedMsg = await conversation.renderMessageIntoString(
           'hi', {'enable_thinking': true});
       expect(renderedMsg).toBe('<start_of_turn>user\nhi<end_of_turn>');
       expect(mockWasmConversation.renderMessageIntoString)
           .toHaveBeenCalledWith(
               JSON.stringify({role: 'user', content: 'hi'}), [],
               JSON.stringify({'enable_thinking': true}));

       const renderedPreface = await conversation.renderPrefaceIntoString();
       expect(renderedPreface)
           .toBe('<start_of_turn>system\nbe brief<end_of_turn>');
       expect(mockWasmConversation.renderPrefaceIntoString)
           .toHaveBeenCalledWith('');

       const renderedPrefaceWithContext =
           await conversation.renderPrefaceIntoString(
               {'enable_thinking': false});
       expect(renderedPrefaceWithContext)
           .toBe('<start_of_turn>system\nbe brief<end_of_turn>');
       expect(mockWasmConversation.renderPrefaceIntoString)
           .toHaveBeenCalledWith(JSON.stringify({'enable_thinking': false}));

       const renderErr = new Error('template failed');
       mockWasmConversation.renderMessageIntoString.and.returnValue(renderErr);
       await expectAsync(conversation.renderMessageIntoString('hi'))
           .toBeRejectedWith(renderErr);

       const prefaceErr = new Error('preface template failed');
       mockWasmConversation.renderPrefaceIntoString.and.returnValue(prefaceErr);
       await expectAsync(conversation.renderPrefaceIntoString())
           .toBeRejectedWith(prefaceErr);

       await conversation.close();
       await expectAsync(conversation.renderMessageIntoString('hi'))
           .toBeRejectedWithError('Conversation is closed.');
       await expectAsync(conversation.renderPrefaceIntoString())
           .toBeRejectedWithError('Conversation is closed.');
     });

  it('rejects getBenchmarkInfo when Wasm returns an error', async () => {
    const conversation =
        new Conversation(mockWasmConversation, mockWasmEngine, mockMutexes);
    const benchmarkErr = new Error('Benchmark is not enabled.');
    mockWasmConversation.getBenchmarkInfo.and.returnValue(benchmarkErr);

    await expectAsync(conversation.getBenchmarkInfo())
        .toBeRejectedWith(benchmarkErr);
  });

  it('forwards the visual token budget', async () => {
    const conversation = new Conversation(
        mockWasmConversation, mockWasmEngine, mockMutexes,
        /* visualTokenBudget= */ 140);

    mockWasmConversation.sendMessage.and.returnValue(
        Promise.resolve(JSON.stringify({role: 'assistant', content: 'hello'})));

    await conversation.sendMessage('hi');

    expect(mockWasmConversation.sendMessage)
        .toHaveBeenCalledWith(
            JSON.stringify({role: 'user', content: 'hi'}), [], 140, undefined);
  });

  it('extracts binary image data into blobs array and forwards visualTokenBudget in streaming',
     async () => {
       const conversation = new Conversation(
           mockWasmConversation, mockWasmEngine, mockMutexes,
           /* visualTokenBudget= */ 280);

       mockWasmConversation.sendMessageAsync.and.callFake(
           (messageJson, blobs, callback, visualTokenBudget) => {
             callback(
                 JSON.stringify({role: 'assistant', content: 'apple'}), false,
                 null);
             callback(null, true, null);
             return Promise.resolve();
           });

       const imageBytes = new Uint8Array([104, 105]);
       const imageBlob = new Blob([new Uint8Array([1, 2, 3])]);
       const stream = conversation.sendMessageStream({
         role: 'user',
         content: [
           {type: 'image', data: imageBytes},
           {type: 'image', data: imageBlob},
           {type: 'image', data: 'aGk='},
           {type: 'text', text: 'What is this?'},
         ],
       });

       const reader = stream.getReader();
       const chunk = await reader.read();
       expect(chunk.done).toBeFalse();
       expect(chunk.value?.content).toBe('apple');
       const done = await reader.read();
       expect(done.done).toBeTrue();

       expect(mockWasmConversation.sendMessageAsync)
           .toHaveBeenCalledWith(
               JSON.stringify({
                 role: 'user',
                 content: [
                   {type: 'image', blob_index: 0},
                   {type: 'image', blob_index: 1},
                   {type: 'image', blob: 'aGk='},
                   {type: 'text', text: 'What is this?'},
                 ],
               }),
               [imageBytes, new Uint8Array([1, 2, 3])],
               jasmine.any(Function), 280, undefined);
     });

  it('handles stream error and does not throw TypeError on close', async () => {
    const conversation =
        new Conversation(mockWasmConversation, mockWasmEngine, mockMutexes);

    mockWasmConversation.sendMessageAsync.and.callFake(
        (messageJson, blobs, callback) => {
          callback(
              null, false,
              Object.assign(
                  new Error('Some WASM error'), {code: StatusCode.INTERNAL}));
          return Promise.resolve();
        });

    const stream = conversation.sendMessageStream('hi');
    const reader = stream.getReader();

    await expectAsync(reader.read()).toBeRejectedWithError('Some WASM error');

    // Wait a bit to allow async executeGeneration to finish and potentially throw.
    await new Promise(resolve => setTimeout(resolve, 50));
  });

  it('errors the stream when sendMessageAsync returns a Wasm error',
     async () => {
       const conversation =
           new Conversation(mockWasmConversation, mockWasmEngine, mockMutexes);
       const wasmError = Object.assign(
           new Error('Failed to decode image'),
           {code: StatusCode.INVALID_ARGUMENT});

       mockWasmConversation.sendMessageAsync.and.resolveTo(wasmError);

       const reader = conversation.sendMessageStream('hi').getReader();

       await expectAsync(reader.read())
           .toBeRejectedWith(jasmine.objectContaining({
             message: 'Failed to decode image',
             code: StatusCode.INVALID_ARGUMENT,
           }));
       expect(mockWasmEngine.waitUntilDone).not.toHaveBeenCalled();

       // A later message on the same conversation should still succeed.
       mockWasmConversation.sendMessage.and.resolveTo(
           JSON.stringify({role: 'assistant', content: 'recovered'}));
       const response = await conversation.sendMessage('next');
       expect(response.content).toBe('recovered');
     });

  it('ignores late stream callbacks after sendMessageAsync fails', async () => {
    const conversation =
        new Conversation(mockWasmConversation, mockWasmEngine, mockMutexes);
    const wasmError = Object.assign(
        new Error('Failed to start'), {code: StatusCode.INVALID_ARGUMENT});
    let capturedCallback!: (
        chunk: string|null, isDone: boolean, error: WasmError|null) => void;

    mockWasmConversation.sendMessageAsync.and.callFake(
        (messageJson, blobs, callback) => {
          capturedCallback = callback;
          return Promise.resolve(wasmError);
        });

    const reader = conversation.sendMessageStream('hi').getReader();
    await expectAsync(reader.read()).toBeRejectedWith(jasmine.objectContaining({
      message: 'Failed to start',
      code: StatusCode.INVALID_ARGUMENT,
    }));

    // Start a subsequent turn so the conversation is busy.
    let finishSecondSend!: () => void;
    mockWasmConversation.sendMessage.and.returnValue(
        new Promise<string>((resolve) => {
          finishSecondSend = () =>
              resolve(JSON.stringify({role: 'assistant', content: 'second'}));
        }));
    const secondSend = conversation.sendMessage('second');

    try {
      // A stale callback from the failed turn must not clear isBusy for the
      // active turn.
      capturedCallback(
          null, false,
          Object.assign(new Error('late error'), {code: StatusCode.INTERNAL}));
      expect(() => conversation.sendMessageStream('overlapping'))
          .toThrowError(/Conversation is busy/);
    } finally {
      finishSecondSend();
    }
    expect((await secondSend).content).toBe('second');
  });

  it('returns the end of turn with the response', async () => {
    const conversation =
        new Conversation(mockWasmConversation, mockWasmEngine, mockMutexes);

    mockWasmConversation.sendMessage.and.resolveTo(JSON.stringify({
      role: 'assistant',
      content: 'hello',
      finish_reason: 'stop',
      executor_stats: EXECUTOR_STATS,
    }));

    const response = await conversation.sendMessage('hi');

    expect(response.content).toBe('hello');
    expect(response.finish_reason).toBe('stop');
    expect(response.executor_stats as unknown).toEqual(EXECUTOR_STATS);
  });

  it('leaves the end-of-turn fields out of messages it sends', async () => {
    const conversation =
        new Conversation(mockWasmConversation, mockWasmEngine, mockMutexes);
    mockWasmConversation.sendMessage.and.resolveTo(
        JSON.stringify({role: 'assistant', content: 'hello'}));

    await conversation.sendMessage({
      role: 'assistant',
      content: 'hello',
      finish_reason: 'stop',
      executor_stats: EXECUTOR_STATS,
    });

    expect(mockWasmConversation.sendMessage)
        .toHaveBeenCalledWith(
            JSON.stringify({role: 'assistant', content: 'hello'}), [], 0,
            undefined);
  });

  it('streams the end of turn as the last element', async () => {
    const conversation =
        new Conversation(mockWasmConversation, mockWasmEngine, mockMutexes);

    mockWasmConversation.sendMessageAsync.and.callFake(
        (messageJson, blobs, callback) => {
          callback(
              JSON.stringify({role: 'assistant', content: 'hello'}), false,
              null);
          callback(
              JSON.stringify({
                role: 'assistant',
                finish_reason: 'max_tokens',
                executor_stats: EXECUTOR_STATS,
              }),
              true, null);
          return Promise.resolve();
        });

    const chunks: Message[] = [];
    for await (const chunk of conversation.sendMessageStream('hi')) {
      chunks.push(chunk);
    }

    expect(chunks.length).toBe(2);
    expect(chunks[0].content).toBe('hello');
    expect(chunks[0].finish_reason).toBeUndefined();
    expect(chunks[1] as unknown).toEqual({
      role: 'assistant',
      finish_reason: 'max_tokens',
      executor_stats: EXECUTOR_STATS,
    });
  });

  it('delegates the deprecated sendMessageStreaming to sendMessageStream',
     async () => {
       const conversation =
           new Conversation(mockWasmConversation, mockWasmEngine, mockMutexes);
       mockWasmConversation.sendMessageAsync.and.callFake(
           (messageJson, blobs, callback) => {
             callback(
                 JSON.stringify({role: 'assistant', content: 'hello'}), false,
                 null);
             return Promise.resolve();
           });
       const streamSpy =
           spyOn(conversation, 'sendMessageStream').and.callThrough();

       const chunks: Message[] = [];
       for await (const chunk of conversation.sendMessageStreaming('hi')) {
         chunks.push(chunk);
       }

       expect(streamSpy).toHaveBeenCalledOnceWith('hi');
       expect(chunks.map(chunk => chunk.content)).toEqual(['hello']);
     });

  it('streams no end of turn for the legacy null final chunk', async () => {
    const conversation =
        new Conversation(mockWasmConversation, mockWasmEngine, mockMutexes);
    mockWasmConversation.sendMessageAsync.and.callFake(
        (messageJson, blobs, callback) => {
          callback(null, true, null);
          return Promise.resolve();
        });

    const reader = conversation.sendMessageStream('hi').getReader();

    expect((await reader.read()).done).toBeTrue();
  });

  it('parses the shared end-of-turn testdata', async () => {
    // The tests of every binding parse this file, and the C++
    // end_of_turn_test checks that it matches the writer.
    const response = await fetch('/testdata/end_of_turn.json');
    expect(response.ok).toBeTrue();
    const endOfTurnJson = await response.text();
    const conversation =
        new Conversation(mockWasmConversation, mockWasmEngine, mockMutexes);
    mockWasmConversation.sendMessageAsync.and.callFake(
        (messageJson, blobs, callback) => {
          callback(endOfTurnJson, true, null);
          return Promise.resolve();
        });

    const chunks: Message[] = [];
    for await (const chunk of conversation.sendMessageStream('hi')) {
      chunks.push(chunk);
    }

    // Unknown keys like `future_field` pass through, like in sync responses.
    expect(chunks.length).toBe(1);
    expect(chunks[0] as unknown).toEqual({
      role: 'assistant',
      finish_reason: 'max_tokens',
      executor_stats: {
        module_name: 'LLM',
        metrics: {plain_steps: 3, acceptance_rate: 0.5},
        latencies_us: {plain_step_time: 51234},
        substats: [{
          module_name: 'Drafter',
          metrics: {draft_steps: 2},
          latencies_us: {},
          substats: [],
        }],
      },
      future_field: {ignored: [1]},
    });
  });

  it('drops a malformed end of turn without failing the stream', async () => {
    const conversation =
        new Conversation(mockWasmConversation, mockWasmEngine, mockMutexes);
    mockWasmConversation.sendMessageAsync.and.callFake(
        (messageJson, blobs, callback) => {
          callback(
              JSON.stringify({role: 'assistant', content: 'hello'}), false,
              null);
          callback('not json', true, null);
          return Promise.resolve();
        });

    const chunks: Message[] = [];
    for await (const chunk of conversation.sendMessageStream('hi')) {
      chunks.push(chunk);
    }

    expect(chunks.length).toBe(1);
    expect(chunks[0].content).toBe('hello');
  });

  it('streams malformed executor stats as null', async () => {
    const conversation =
        new Conversation(mockWasmConversation, mockWasmEngine, mockMutexes);
    mockWasmConversation.sendMessageAsync.and.callFake(
        (messageJson, blobs, callback) => {
          callback(
              JSON.stringify({
                role: 'assistant',
                finish_reason: 'stop',
                executor_stats: 3,
              }),
              true, null);
          return Promise.resolve();
        });

    const chunks: Message[] = [];
    for await (const chunk of conversation.sendMessageStream('hi')) {
      chunks.push(chunk);
    }

    expect(chunks.length).toBe(1);
    expect(chunks[0] as unknown).toEqual({
      role: 'assistant',
      finish_reason: 'stop',
      executor_stats: null,
    });
  });

  it('streams no end of turn when the turn fails after its final chunk',
     async () => {
       const conversation =
           new Conversation(mockWasmConversation, mockWasmEngine, mockMutexes);
       mockWasmConversation.sendMessageAsync.and.callFake(
           (messageJson, blobs, callback) => {
             callback(
                 JSON.stringify({
                   role: 'assistant',
                   finish_reason: 'stop',
                   executor_stats: null,
                 }),
                 true, null);
             return Promise.resolve();
           });
       mockWasmEngine.waitUntilDone.and.rejectWith(
           new Error('Execution failed'));

       const reader = conversation.sendMessageStream('hi').getReader();

       await expectAsync(reader.read()).toBeRejectedWithError('Execution failed');
     });

  it('propagates typed LiteRtLmError status codes from streaming callback and startup errors',
     async () => {
       const conversation =
           new Conversation(mockWasmConversation, mockWasmEngine, mockMutexes);
       const callbackErr = Object.assign(new Error('context exceeded'), {
         code: StatusCode.RESOURCE_EXHAUSTED,
       });
       mockWasmConversation.sendMessageAsync.and.callFake(
           (messageJson, blobs, callback) => {
             callback(null, true, callbackErr);
             return Promise.resolve();
           });

       let caughtCallbackErr: unknown;
       try {
         await conversation.sendMessageStream('hi').getReader().read();
       } catch (e) {
         caughtCallbackErr = e;
       }
       expect(caughtCallbackErr).toBeInstanceOf(LiteRtLmError);
       expect((caughtCallbackErr as LiteRtLmError).code)
           .toBe(StatusCode.RESOURCE_EXHAUSTED);
       expect((caughtCallbackErr as LiteRtLmError).message)
           .toBe('context exceeded');

       const startupErr = Object.assign(new Error('invalid message'), {
         code: StatusCode.INVALID_ARGUMENT,
       });
       mockWasmConversation.sendMessageAsync.and.resolveTo(startupErr);

       let caughtStartupErr: unknown;
       try {
         await conversation.sendMessageStream('hi').getReader().read();
       } catch (e) {
         caughtStartupErr = e;
       }
       expect(caughtStartupErr).toBeInstanceOf(LiteRtLmError);
       expect((caughtStartupErr as LiteRtLmError).code)
           .toBe(StatusCode.INVALID_ARGUMENT);
       expect((caughtStartupErr as LiteRtLmError).message)
           .toBe('invalid message');
     });

  it('forwards cancel() to wasm cancelProcess()', () => {
    const conversation =
        new Conversation(mockWasmConversation, mockWasmEngine, mockMutexes);

    conversation.cancel();

    expect(mockWasmConversation.cancelProcess).toHaveBeenCalledTimes(1);
  });

  it('calls cancelProcess() when a streaming response is cancelled',
     async () => {
       const conversation =
           new Conversation(mockWasmConversation, mockWasmEngine, mockMutexes);
       let finishWait: () => void = () => {};
       mockWasmConversation.sendMessageAsync.and.callFake(
           (messageJson, blobs, callback) => {
             callback(
                 JSON.stringify({role: 'assistant', content: 'chunk1'}), false,
                 null);
             return Promise.resolve();
           });
       mockWasmEngine.waitUntilDone.and.returnValue(new Promise<void>(resolve => {
         finishWait = resolve;
       }));

       const reader = conversation.sendMessageStream('hi').getReader();
       const first = await reader.read();
       expect(first.done).toBeFalse();
       expect(first.value?.content).toBe('chunk1');

       await reader.cancel();
       expect(mockWasmConversation.cancelProcess).toHaveBeenCalledTimes(1);

       finishWait();
     });

  it('clones conversation properly and allows independent message sending',
     async () => {
       const conversation = new Conversation(
           mockWasmConversation, mockWasmEngine, mockMutexes,
           /* visualTokenBudget= */ 70);

       const mockClonedWasmConversation = jasmine.createSpyObj(
           'WasmConversation', ['sendMessage', 'delete']);
       mockWasmConversation.clone.and.returnValue(mockClonedWasmConversation);
       mockClonedWasmConversation.sendMessage.and.returnValue(Promise.resolve(
           JSON.stringify({role: 'assistant', content: 'cloned response'})));

       const clonedConversation = await conversation.clone();
       expect(clonedConversation).toBeDefined();
       expect(mockWasmConversation.clone).toHaveBeenCalled();

       const response = await clonedConversation.sendMessage('test');
       expect(response.content).toBe('cloned response');
       expect(mockClonedWasmConversation.sendMessage)
           .toHaveBeenCalledWith(
               JSON.stringify({role: 'user', content: 'test'}), [], 70,
               undefined);
     });

  it('throws an error when cloning a busy conversation', async () => {
    const conversation =
        new Conversation(mockWasmConversation, mockWasmEngine, mockMutexes);
    let finishSend: () => void = () => {};
    mockWasmConversation.sendMessage.and.returnValue(
        new Promise<string>(resolve => {
          finishSend = () =>
              resolve(JSON.stringify({role: 'assistant', content: 'done'}));
        }));

    const p = conversation.sendMessage('hi');
    await expectAsync(conversation.clone())
        .toBeRejectedWithError(/Conversation is busy/);
    finishSend();
    await p;
  });

  describe('Engine.createConversation ConversationConfig defaults', () => {
    let createCustomSpy: jasmine.Spy;
    let createDefaultSpy: jasmine.Spy;
    let mockSessionConfig: {
      delete: jasmine.Spy;
      setVisionModalityEnabled: jasmine.Spy;
      setAudioModalityEnabled: jasmine.Spy;
      setMaxOutputTokens: jasmine.Spy;
      getMutableSamplerParams: jasmine.Spy;
    };
    let mockConversationConfig: {delete: jasmine.Spy};

    function createTestEngine(backend: Backend, options: {
      useAutosizedRingbuffers?: boolean;
      visionBackend?: Backend;
      audioBackend?: Backend;
    } = {}): Engine {
      const mockSamplerParams = {
        setType: jasmine.createSpy('samplerParams.setType'),
        setK: jasmine.createSpy('samplerParams.setK'),
        setP: jasmine.createSpy('samplerParams.setP'),
        setTemperature: jasmine.createSpy('samplerParams.setTemperature'),
        setSeed: jasmine.createSpy('samplerParams.setSeed'),
      };
      mockSessionConfig = {
        delete: jasmine.createSpy('sessionConfig.delete'),
        setVisionModalityEnabled:
            jasmine.createSpy('sessionConfig.setVisionModalityEnabled'),
        setAudioModalityEnabled:
            jasmine.createSpy('sessionConfig.setAudioModalityEnabled'),
        setMaxOutputTokens:
            jasmine.createSpy('sessionConfig.setMaxOutputTokens'),
        getMutableSamplerParams:
            jasmine.createSpy('sessionConfig.getMutableSamplerParams')
                .and.returnValue(mockSamplerParams),
      };
      mockConversationConfig = {
        delete: jasmine.createSpy('conversationConfig.delete')
      };
      createCustomSpy = jasmine.createSpy('createCustom')
                            .and.returnValue(mockConversationConfig);
      createDefaultSpy = jasmine.createSpy('createDefault')
                             .and.returnValue(mockConversationConfig);
      const mockWasm = {
        SessionConfig: {
          createDefault: () => mockSessionConfig,
        },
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
        settings: {
          backend,
          visionBackend: options.visionBackend,
          audioBackend: options.audioBackend,
          backendConfig: {
            use_autosized_ringbuffers:
                options.useAutosizedRingbuffers ?? false,
          },
        },
        mutexes: mockMutexes,
      }) as Engine;
    }

    it('uses ConversationConfig.createDefault when no config is passed on text-only engines',
       async () => {
         const engine = createTestEngine(Backend.GPU_ARTISAN);
         await engine.createConversation();
         expect(createDefaultSpy).toHaveBeenCalledWith(mockWasmEngine);
         expect(createCustomSpy).not.toHaveBeenCalled();
       });

    it('leaves unset booleans undefined when no config is passed on multimodal engines',
       async () => {
         const engine = createTestEngine(
             Backend.GPU_ARTISAN, {visionBackend: Backend.GPU});
         await engine.createConversation();
         expect(createDefaultSpy).not.toHaveBeenCalled();
         expect(mockSessionConfig.setVisionModalityEnabled)
             .toHaveBeenCalledWith(true);
         expect(createCustomSpy)
             .toHaveBeenCalledWith(
                 mockWasmEngine, mockSessionConfig, undefined, undefined,
                 undefined, '', undefined);
       });

    it('leaves unset booleans undefined for empty and partial configs across backends',
       async () => {
         for (const [backend, useAutosizedRingbuffers] of [
                  [Backend.GPU_ARTISAN, true],
                  [Backend.GPU_ARTISAN, false],
                  [Backend.GPU, false],
                  [Backend.CPU, false],
         ] as const) {
           const emptyEngine =
               createTestEngine(backend, {useAutosizedRingbuffers});
           await emptyEngine.createConversation({});
           expect(createCustomSpy)
               .toHaveBeenCalledWith(
                   mockWasmEngine, mockSessionConfig, undefined, undefined,
                   undefined, '', undefined);

           const partialEngine =
               createTestEngine(backend, {useAutosizedRingbuffers});
           await partialEngine.createConversation({
             sessionConfig: {maxOutputTokens: 64},
             preface: {messages: [{role: 'system', content: 'Be brief.'}]},
           });
           expect(mockSessionConfig.setMaxOutputTokens)
               .toHaveBeenCalledWith(64);
           expect(createCustomSpy)
               .toHaveBeenCalledWith(
                   mockWasmEngine, mockSessionConfig, undefined, undefined,
                   undefined,
                   JSON.stringify(
                       {messages: [{role: 'system', content: 'Be brief.'}]}),
                   undefined);
         }
       });

    it('forwards explicit ConversationConfig boolean overrides', async () => {
      const gpuArtisanEngine = createTestEngine(
          Backend.GPU_ARTISAN, {useAutosizedRingbuffers: true});
      await gpuArtisanEngine.createConversation({
        enableConstrainedDecoding: true,
        prefillPrefaceOnInit: true,
        filterChannelContentFromKvCache: false,
      });
      expect(createCustomSpy)
          .toHaveBeenCalledWith(
              mockWasmEngine, mockSessionConfig, true, true, false, '',
              undefined);

      const cpuEngine = createTestEngine(Backend.CPU);
      await cpuEngine.createConversation({
        enableConstrainedDecoding: false,
        prefillPrefaceOnInit: false,
        filterChannelContentFromKvCache: true,
      });
      expect(createCustomSpy)
          .toHaveBeenCalledWith(
              mockWasmEngine, mockSessionConfig, false, false, true, '',
              undefined);
    });

    it('leaves the end-of-turn fields out of the preface', async () => {
      const engine = createTestEngine(Backend.CPU);
      await engine.createConversation({
        preface: {
          messages: [{
            role: 'assistant',
            content: 'hello',
            finish_reason: 'stop',
            executor_stats: EXECUTOR_STATS,
          }],
        },
      });
      expect(createCustomSpy)
          .toHaveBeenCalledWith(
              mockWasmEngine, mockSessionConfig, undefined, undefined,
              undefined,
              JSON.stringify(
                  {messages: [{role: 'assistant', content: 'hello'}]}),
              undefined);
    });

    it('closes idempotently and rejects createConversation and createSession after close()',
       async () => {
         const engine = createTestEngine(Backend.CPU);
         const deleteCallback =
             (engine as unknown as {deleteCallback: jasmine.Spy})
                 .deleteCallback;

         await engine.close();
         await engine.close();
         expect(deleteCallback).toHaveBeenCalledTimes(1);

         await expectAsync(engine.createConversation())
             .toBeRejectedWithError('Engine is closed.');
         await expectAsync(engine.createSession())
             .toBeRejectedWithError('Engine is closed.');
       });

    it('forwards top-level systemMessage and initialMessages into preface',
       async () => {
         const engine = createTestEngine(Backend.CPU);

         await engine.createConversation({
           systemMessage: 'Be concise.',
           initialMessages: [
             {role: 'user', content: 'Hi'},
             {
               role: 'assistant',
               content: 'Hello!',
               finish_reason: 'stop',
               executor_stats: EXECUTOR_STATS,
             },
           ],
         });
         expect(createCustomSpy)
             .toHaveBeenCalledWith(
                 mockWasmEngine, mockSessionConfig, undefined, undefined,
                 undefined,
                 JSON.stringify({
                   messages: [
                     {role: 'system', content: 'Be concise.'},
                     {role: 'user', content: 'Hi'},
                     {role: 'assistant', content: 'Hello!'},
                   ],
                 }),
                 undefined);
       });

    it('forwards initialMessages without adding a system message when systemMessage is omitted',
       async () => {
         const engine = createTestEngine(Backend.CPU);

         await engine.createConversation({
           initialMessages: [
             {role: 'user', content: 'Hi'},
             {role: 'assistant', content: 'Hello!'},
           ],
         });
         expect(createCustomSpy)
             .toHaveBeenCalledWith(
                 mockWasmEngine, mockSessionConfig, undefined, undefined,
                 undefined,
                 JSON.stringify({
                   messages: [
                     {role: 'user', content: 'Hi'},
                     {role: 'assistant', content: 'Hello!'},
                   ],
                 }),
                 undefined);
       });

    it('normalizes Message systemMessage role to system and keeps empty string',
       async () => {
         const engine = createTestEngine(Backend.CPU);

         await engine.createConversation({
           systemMessage: {
             role: 'user',
             content: 'Act as a compiler.',
             finish_reason: 'stop',
           },
         });
         expect(createCustomSpy)
             .toHaveBeenCalledWith(
                 mockWasmEngine, mockSessionConfig, undefined, undefined,
                 undefined,
                 JSON.stringify({
                   messages: [{role: 'system', content: 'Act as a compiler.'}],
                 }),
                 undefined);

         createCustomSpy.calls.reset();
         await engine.createConversation({systemMessage: ''});
         expect(createCustomSpy)
             .toHaveBeenCalledWith(
                 mockWasmEngine, mockSessionConfig, undefined, undefined,
                 undefined,
                 JSON.stringify({
                   messages: [{role: 'system', content: ''}],
                 }),
                 undefined);
       });

    it('rejects systemMessage when initialMessages or preface.messages already starts with a system message',
       async () => {
         const engine = createTestEngine(Backend.CPU);

         await expectAsync(engine.createConversation({
           systemMessage: 'Outer prompt',
           initialMessages: [{role: 'system', content: 'Inner prompt'}],
         })).toBeRejectedWithError(/systemMessage.*system/);

         await expectAsync(engine.createConversation({
           systemMessage: '',
           preface: {messages: [{role: 'system', content: 'Inner prompt'}]},
         })).toBeRejectedWithError(/systemMessage.*system/);

         expect(createCustomSpy).not.toHaveBeenCalled();
       });

    it('prepends systemMessage when preface has tools or messages',
       async () => {
         const engine = createTestEngine(Backend.CPU);
         const tools = [{name: 'lookup'}];

         await engine.createConversation({
           systemMessage: 'Use tools.',
           preface: {
             tools,
             messages: [{role: 'user', content: 'Prior question'}],
           },
         });
         expect(createCustomSpy)
             .toHaveBeenCalledWith(
                 mockWasmEngine, mockSessionConfig, undefined, undefined,
                 undefined,
                 JSON.stringify({
                   tools,
                   messages: [
                     {role: 'system', content: 'Use tools.'},
                     {role: 'user', content: 'Prior question'},
                   ],
                 }),
                 undefined);
       });

    it('rejects setting both initialMessages and preface.messages',
       async () => {
         const engine = createTestEngine(Backend.CPU);

         await expectAsync(engine.createConversation({
           initialMessages: [{role: 'user', content: 'a'}],
           preface: {messages: [{role: 'user', content: 'b'}]},
         })).toBeRejectedWithError(/initialMessages.*preface\.messages/);
         expect(createCustomSpy).not.toHaveBeenCalled();
       });

    it('forwards top-level samplerConfig into sessionConfig', async () => {
      const engine = createTestEngine(Backend.CPU);

      await engine.createConversation({
        samplerConfig: {
          type: SamplerType.TOP_P,
          k: 40,
          p: 0.9,
          temperature: 0.7,
          seed: 42,
        },
      });
      const samplerParams =
          mockSessionConfig.getMutableSamplerParams.calls.mostRecent()
              .returnValue;
      expect(samplerParams.setType)
          .toHaveBeenCalledWith({value: SamplerType.TOP_P});
      expect(samplerParams.setK).toHaveBeenCalledWith(40);
      expect(samplerParams.setP).toHaveBeenCalledWith(0.9);
      expect(samplerParams.setTemperature).toHaveBeenCalledWith(0.7);
      expect(samplerParams.setSeed).toHaveBeenCalledWith(42);
    });

    it('forwards only the set samplerConfig fields, keeping the model type',
       async () => {
         const engine = createTestEngine(Backend.CPU);

         await engine.createConversation({samplerConfig: {temperature: 0.8}});
         const samplerParams =
             mockSessionConfig.getMutableSamplerParams.calls.mostRecent()
                 .returnValue;
         // Unset fields, including the type, keep the model's defaults in the
         // runtime.
         expect(samplerParams.setTemperature).toHaveBeenCalledWith(0.8);
         expect(samplerParams.setType).not.toHaveBeenCalled();
         expect(samplerParams.setK).not.toHaveBeenCalled();
         expect(samplerParams.setP).not.toHaveBeenCalled();
         expect(samplerParams.setSeed).not.toHaveBeenCalled();
       });

    it('forwards a samplerConfig type without setting its unset fields',
       async () => {
         const engine = createTestEngine(Backend.CPU);

         await engine.createConversation(
             {samplerConfig: {type: SamplerType.TOP_K, k: 5}});
         const samplerParams =
             mockSessionConfig.getMutableSamplerParams.calls.mostRecent()
                 .returnValue;
         expect(samplerParams.setType)
             .toHaveBeenCalledWith({value: SamplerType.TOP_K});
         expect(samplerParams.setK).toHaveBeenCalledWith(5);
         expect(samplerParams.setP).not.toHaveBeenCalled();
         expect(samplerParams.setTemperature).not.toHaveBeenCalled();
         expect(samplerParams.setSeed).not.toHaveBeenCalled();
       });

    it('rejects setting both samplerConfig and sessionConfig.samplerParams',
       async () => {
         const engine = createTestEngine(Backend.CPU);

         await expectAsync(engine.createConversation({
           samplerConfig: {type: SamplerType.GREEDY},
           sessionConfig: {samplerParams: {type: SamplerType.TOP_P}},
         })).toBeRejectedWithError(/samplerConfig.*samplerParams/);
         expect(createCustomSpy).not.toHaveBeenCalled();
       });

    describe('built-in tool calling', () => {
      it('normalizes flat, wrapped, and WebMcpTool tools into preface without execute',
         async () => {
           const engine = createTestEngine(Backend.CPU);
           const flatTool: ToolWithImplementation = {
             name: 'get_weather',
             description: 'Get weather',
             parameters: {type: 'object', properties: {city: {type: 'string'}}},
             execute: async () => ({temp: 72}),
           };
           const wrappedTool: ToolWithImplementation = {
             type: 'function',
             function: {name: 'get_time', description: 'Get time'},
             execute: async () => ({time: '12:00'}),
           };
           const mcpTool: WebMcpTool = {
             name: 'search_docs',
             description: 'Search docs',
             inputSchema: {type: 'object', properties: {q: {type: 'string'}}},
             execute: async () => ({hits: []}),
           };

           await engine.createConversation({
             tools: [flatTool, wrappedTool, mcpTool],
           });

           expect(createCustomSpy)
               .toHaveBeenCalledWith(
                   mockWasmEngine, mockSessionConfig, undefined, undefined,
                   undefined,
                   JSON.stringify({
                     tools: [
                       {
                         type: 'function',
                         function: {
                           name: 'get_weather',
                           description: 'Get weather',
                           parameters: {
                             type: 'object',
                             properties: {city: {type: 'string'}},
                           },
                         },
                       },
                       {
                         type: 'function',
                         function: {name: 'get_time', description: 'Get time'},
                       },
                       {
                         type: 'function',
                         function: {
                           name: 'search_docs',
                           description: 'Search docs',
                           parameters: {
                             type: 'object',
                             properties: {q: {type: 'string'}},
                           },
                         },
                       },
                     ],
                   }),
                   undefined);
         });

      it('omits preface tools when an empty tools array is passed', async () => {
        const engine = createTestEngine(Backend.CPU);
        await engine.createConversation({tools: []});
        expect(createCustomSpy)
            .toHaveBeenCalledWith(
                mockWasmEngine, mockSessionConfig, undefined, undefined,
                undefined, '', undefined);
      });

      it('validates tools config conflicts, names, and execute',
         async () => {
           const engine = createTestEngine(Backend.CPU);
           const dummyTool: ToolWithImplementation = {
             name: 'dummy',
             execute: async () => ({}),
           };

           await expectAsync(engine.createConversation({
             tools: [dummyTool],
             preface: {tools: [{name: 'other'}]},
           })).toBeRejectedWithError(/ConversationConfig\.tools.*preface\.tools/);

           await expectAsync(engine.createConversation({
             preface: {tools: [{name: 'other'}]},
             automaticToolCalling: true,
           })).toBeRejectedWithError(/automaticToolCalling.*ConversationConfig\.tools/);

           await expectAsync(engine.createConversation({
             tools: [{name: 'no_exec'} as Tool],
           })).toBeRejectedWithError(/Tool no_exec must have an execute function/);

           await expectAsync(engine.createConversation({
             tools: [{name: '', execute: async () => ({})}],
           })).toBeRejectedWithError(/Tool must have a name/);

           await expectAsync(engine.createConversation({
             tools: [dummyTool, {name: 'dummy', execute: async () => ({})}],
           })).toBeRejectedWithError(/Duplicate tool name dummy provided/);

           expect(createCustomSpy).not.toHaveBeenCalled();
         });

      it('allows declaration-only tools and returns raw tool_calls when automaticToolCalling is false',
         async () => {
           const engine = createTestEngine(Backend.CPU);
           const executeSpy = jasmine.createSpy('execute');
           const conversation = await engine.createConversation({
             tools: [
               {name: 'decl_only'},
               {name: 'with_exec', execute: executeSpy},
             ],
             automaticToolCalling: false,
           });

           const toolCallResponse: Message = {
             role: 'assistant',
             tool_calls: [{
               type: 'function',
               function: {name: 'with_exec', arguments: {a: 1}},
             }],
             finish_reason: 'stop',
             executor_stats: null,
           };
           mockWasmConversation.sendMessage.and.resolveTo(
               JSON.stringify(toolCallResponse));

           const response = await conversation.sendMessage('hi');
           expect(response.tool_calls?.length).toBe(1);
           expect(response.tool_calls?.[0].function.name).toBe('with_exec');
           expect(executeSpy).not.toHaveBeenCalled();

           mockWasmConversation.sendMessageAsync.and.callFake(
               (messageJson, blobs, callback) => {
                 callback(JSON.stringify(toolCallResponse), false, null);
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
           for await (const chunk of conversation.sendMessageStream('hi')) {
             chunks.push(chunk);
           }
           expect(chunks.length).toBe(2);
           expect(chunks[0].tool_calls?.[0].function.name).toBe('with_exec');
           expect(executeSpy).not.toHaveBeenCalled();
         });

      it('executes tools automatically in parallel and handles errors (sendMessage)',
         async () => {
           const engine = createTestEngine(Backend.CPU);
           let firstStarted = false;
           let unlockFirst!: () => void;
           const firstGate = new Promise<void>(r => {
             unlockFirst = r;
           });

           const conversation = await engine.createConversation({
             tools: [
               {
                 name: 'tool_one',
                 execute: async () => {
                   firstStarted = true;
                   await firstGate;
                   return {value: 1};
                 },
               },
               {
                 name: 'tool_two',
                 execute: async () => {
                   expect(firstStarted).toBeTrue();
                   unlockFirst();
                   throw new Error('Boom!');
                 },
               },
             ],
           });

           const responses = [
             JSON.stringify({
               role: 'assistant',
               tool_calls: [
                 {type: 'function', function: {name: 'tool_one', arguments: {}}},
                 {type: 'function', function: {name: 'tool_two', arguments: {}}},
                 {type: 'function', function: {name: 'missing', arguments: {}}},
               ],
               finish_reason: 'stop',
               executor_stats: null,
             }),
             JSON.stringify({
               role: 'assistant',
               content: 'Final answer',
               finish_reason: 'max_tokens',
               executor_stats: EXECUTOR_STATS,
             }),
           ];
           mockWasmConversation.sendMessage.and.callFake(
               async () => responses.shift()!);

           const finalResponse = await conversation.sendMessage('run tools');
           expect(finalResponse.content).toBe('Final answer');
           expect(finalResponse.finish_reason).toBe('max_tokens');
           expect(finalResponse.executor_stats as unknown)
               .toEqual(EXECUTOR_STATS);

           // Verify second Wasm sendMessage received the tool responses.
           expect(mockWasmConversation.sendMessage).toHaveBeenCalledTimes(2);
           const secondCallMsg = JSON.parse(
               mockWasmConversation.sendMessage.calls.argsFor(1)[0]) as Message;
           expect(secondCallMsg.role).toBe('tool');
           const parts = secondCallMsg.content as ToolResponsePart[];
           expect(parts.length).toBe(3);
           expect(parts[0].name).toBe('tool_one');
           expect(parts[0].response as unknown).toEqual({value: 1});
           expect(parts[1].name).toBe('tool_two');
           expect((parts[1].response as JsonObject)['error'] as string)
               .toContain('Error executing tool tool_two: Error: Boom!');
           expect(parts[2].name).toBe('missing');
           expect((parts[2].response as JsonObject)['error'] as string)
               .toContain('Tool missing not found.');
         });

      it('streams automatic tool calling, filters tool_calls, and emits only final end-of-turn',
         async () => {
           const engine = createTestEngine(Backend.CPU);
           const weatherSpy =
               jasmine.createSpy('weather').and.resolveTo({temp: 72});
           const timeSpy =
               jasmine.createSpy('time').and.resolveTo({time: '12:00'});
           const conversation = await engine.createConversation({
             tools: [
               {name: 'get_weather', execute: weatherSpy},
               {name: 'get_time', execute: timeSpy},
             ],
           });

           let callIndex = 0;
           mockWasmConversation.sendMessageAsync.and.callFake(
               (messageJson, blobs, callback) => {
                 callIndex++;
                 if (callIndex === 1) {
                   // Mixed chunk with channel + tool_calls: channel stays,
                   // tool_calls stripped.
                   callback(
                       JSON.stringify({
                         role: 'assistant',
                         channels: {thought: 'Checking weather'},
                         tool_calls: [{
                           type: 'function',
                           function: {
                             name: 'get_weather',
                             arguments: {city: 'Seattle'},
                           },
                         }],
                       }),
                       false, null);
                   // Pure tool_calls chunk is dropped entirely and concatenated
                   // with the earlier tool call.
                   callback(
                       JSON.stringify({
                         role: 'assistant',
                         tool_calls: [{
                           type: 'function',
                           function: {
                             name: 'get_time',
                             arguments: {tz: 'PST'},
                           },
                         }],
                       }),
                       false, null);
                   callback(
                       JSON.stringify({
                         role: 'assistant',
                         finish_reason: 'stop',
                         executor_stats: null,
                       }),
                       true, null);
                 } else {
                   callback(
                       JSON.stringify({
                         role: 'assistant',
                         content: 'It is 72F in Seattle.',
                       }),
                       false, null);
                   callback(
                       JSON.stringify({
                         role: 'assistant',
                         finish_reason: 'max_tokens',
                         executor_stats: EXECUTOR_STATS,
                       }),
                       true, null);
                 }
                 return Promise.resolve();
               });

           const chunks: Message[] = [];
           for await (const chunk of conversation.sendMessageStream(
               'weather?')) {
             chunks.push(chunk);
           }

           expect(weatherSpy).toHaveBeenCalledOnceWith({city: 'Seattle'});
           expect(timeSpy).toHaveBeenCalledOnceWith({tz: 'PST'});
           expect(chunks.length).toBe(3);
           expect(chunks[0] as unknown).toEqual({
             role: 'assistant',
             channels: {thought: 'Checking weather'},
           });
           expect(chunks[1].content).toBe('It is 72F in Seattle.');
           expect(chunks[2] as unknown).toEqual({
             role: 'assistant',
             finish_reason: 'max_tokens',
             executor_stats: EXECUTOR_STATS,
           });
         });

      it('rejects when the recurring tool call limit is exceeded without running the final tool',
         async () => {
           const engine = createTestEngine(Backend.CPU);
           const executeSpy = jasmine.createSpy('execute').and.resolveTo({});
           const conversation = await engine.createConversation({
             tools: [{name: 'loop', execute: executeSpy}],
           });

           const toolCallJson = JSON.stringify({
             role: 'assistant',
             tool_calls: [{
               type: 'function',
               function: {name: 'loop', arguments: {}},
             }],
             finish_reason: 'stop',
             executor_stats: null,
           });
           mockWasmConversation.sendMessage.and.resolveTo(toolCallJson);

           let sendErr: unknown;
           try {
             await conversation.sendMessage('start');
           } catch (e) {
             sendErr = e;
           }
           expect(sendErr).toBeInstanceOf(LiteRtLmError);
           expect((sendErr as LiteRtLmError).code)
               .toBe(StatusCode.RESOURCE_EXHAUSTED);
           expect((sendErr as LiteRtLmError).message)
               .toMatch(/Tool calling exceeded the recurring limit/);
           // Rounds 1..24 ran the tool; round 25 hit the limit before running.
           expect(executeSpy)
               .toHaveBeenCalledTimes(DEFAULT_RECURRING_TOOL_CALL_LIMIT - 1);

           executeSpy.calls.reset();
           mockWasmConversation.sendMessageAsync.and.callFake(
               (messageJson, blobs, callback) => {
                 callback(toolCallJson, false, null);
                 callback(
                     JSON.stringify({
                       role: 'assistant',
                       finish_reason: 'stop',
                       executor_stats: null,
                     }),
                     true, null);
                 return Promise.resolve();
               });

           const streamedChunks: Message[] = [];
           let streamErr: unknown;
           try {
             for await (const chunk of conversation.sendMessageStream(
                 'start')) {
               streamedChunks.push(chunk);
             }
           } catch (e) {
             streamErr = e;
           }
           expect(streamErr).toBeInstanceOf(LiteRtLmError);
           expect((streamErr as LiteRtLmError).code)
               .toBe(StatusCode.RESOURCE_EXHAUSTED);
           expect((streamErr as LiteRtLmError).message)
               .toMatch(/Tool calling exceeded the recurring limit/);
           expect(streamedChunks).toEqual([]);
           expect(executeSpy)
               .toHaveBeenCalledTimes(DEFAULT_RECURRING_TOOL_CALL_LIMIT - 1);
         });

      it('handles cancel() and close() during pending tool execution',
         async () => {
           const engine = createTestEngine(Backend.CPU);
           let resolveTool!: (value: JsonObject) => void;
           let toolStarted = false;
           const conversation = await engine.createConversation({
             tools: [{
               name: 'slow_tool',
               execute: () => {
                 toolStarted = true;
                 return new Promise<JsonObject>(r => {
                   resolveTool = r;
                 });
               },
             }],
           });

           mockWasmConversation.sendMessage.and.resolveTo(JSON.stringify({
             role: 'assistant',
             tool_calls: [{
               type: 'function',
               function: {name: 'slow_tool', arguments: {}},
             }],
           }));

           const sendPromise = conversation.sendMessage('go');
           await new Promise(r => setTimeout(r, 10));
           expect(toolStarted).toBeTrue();

           conversation.cancel();
           resolveTool({ok: true});

           let caught: unknown;
           try {
             await sendPromise;
           } catch (e) {
             caught = e;
           }
           expect(caught).toBeInstanceOf(LiteRtLmError);
           expect((caught as LiteRtLmError).code).toBe(StatusCode.CANCELLED);
           expect((caught as LiteRtLmError).message).toBe('Task cancelled');

           // Subsequent calls on the cancelled conversation keep failing.
           await expectAsync(conversation.sendMessage('again'))
               .toBeRejectedWith(jasmine.objectContaining({
                 message: 'Task cancelled',
                 code: StatusCode.CANCELLED,
               }));
           await expectAsync(
               conversation.sendMessageStream('again').getReader().read())
               .toBeRejectedWith(jasmine.objectContaining({
                 message: 'Task cancelled',
                 code: StatusCode.CANCELLED,
               }));
           await expectAsync(conversation.clone())
               .toBeRejectedWith(jasmine.objectContaining({
                 message: 'Task cancelled',
                 code: StatusCode.CANCELLED,
               }));
           await expectAsync(conversation.getHistory())
               .toBeRejectedWith(jasmine.objectContaining({
                 message: 'Task cancelled',
                 code: StatusCode.CANCELLED,
               }));
           await expectAsync(conversation.getTokenCount())
               .toBeRejectedWith(jasmine.objectContaining({
                 message: 'Task cancelled',
                 code: StatusCode.CANCELLED,
               }));
           await expectAsync(conversation.renderMessageIntoString('again'))
               .toBeRejectedWith(jasmine.objectContaining({
                 message: 'Task cancelled',
                 code: StatusCode.CANCELLED,
               }));
           await expectAsync(conversation.renderPrefaceIntoString())
               .toBeRejectedWith(jasmine.objectContaining({
                 message: 'Task cancelled',
                 code: StatusCode.CANCELLED,
               }));
           // getBenchmarkInfo() remains readable after cancel() until close().
           const fakeBenchmark = {lastPrefillTokenCount: 10} as BenchmarkInfo;
           mockWasmConversation.getBenchmarkInfo.and.returnValue(fakeBenchmark);
           await expectAsync(conversation.getBenchmarkInfo())
               .toBeResolvedTo(fakeBenchmark);

           // Streaming cancellation via reader.cancel() during tool execution.
           let resolveStreamTool!: (value: JsonObject) => void;
           const streamConv = await engine.createConversation({
             tools: [{
               name: 'slow_tool',
               execute: () => new Promise<JsonObject>(r => {
                 resolveStreamTool = r;
               }),
             }],
           });
           mockWasmConversation.sendMessageAsync.and.callFake(
               (messageJson, blobs, callback) => {
                 callback(
                     JSON.stringify({
                       role: 'assistant',
                       tool_calls: [{
                         type: 'function',
                         function: {name: 'slow_tool', arguments: {}},
                       }],
                     }),
                     false, null);
                 callback(null, true, null);
                 return Promise.resolve();
               });
           const reader = streamConv.sendMessageStream('go').getReader();
           const readPromise = reader.read();
           await new Promise(r => setTimeout(r, 10));
           await reader.cancel();
           resolveStreamTool({ok: true});
           expect((await readPromise).done).toBeTrue();

           await expectAsync(streamConv.sendMessage('again'))
               .toBeRejectedWith(jasmine.objectContaining({
                 message: 'Task cancelled',
                 code: StatusCode.CANCELLED,
               }));
           await expectAsync(
               streamConv.sendMessageStream('again').getReader().read())
               .toBeRejectedWith(jasmine.objectContaining({
                 message: 'Task cancelled',
                 code: StatusCode.CANCELLED,
               }));
           await expectAsync(streamConv.clone())
               .toBeRejectedWith(jasmine.objectContaining({
                 message: 'Task cancelled',
                 code: StatusCode.CANCELLED,
               }));

           // Closing during pending tool execution rejects cleanly.
           let resolveCloseTool!: (value: JsonObject) => void;
           const closeConv = await engine.createConversation({
             tools: [{
               name: 'slow_tool',
               execute: () => new Promise<JsonObject>(r => {
                 resolveCloseTool = r;
               }),
             }],
           });
           const closeSend = closeConv.sendMessage('go');
           await new Promise(r => setTimeout(r, 10));
           await closeConv.close();
           resolveCloseTool({ok: true});
           await expectAsync(closeSend)
               .toBeRejectedWithError('Conversation is closed.');
         });

      it('skips tool execution if close() occurs before tools run',
         async () => {
           const engine = createTestEngine(Backend.CPU);
           const executeSpy = jasmine.createSpy('execute').and.resolveTo({});
           const conversation = await engine.createConversation({
             tools: [{name: 'unused_tool', execute: executeSpy}],
           });

           let resolveWasm!: (value: string) => void;
           mockWasmConversation.sendMessage.and.callFake(
               () => new Promise<string>(r => {
                 resolveWasm = r;
               }));

           const sendPromise = conversation.sendMessage('go');
           await new Promise(r => setTimeout(r, 10));
           const closePromise = conversation.close();
           resolveWasm(JSON.stringify({
             role: 'assistant',
             tool_calls: [{
               type: 'function',
               function: {name: 'unused_tool', arguments: {}},
             }],
           }));
           await closePromise;
           await expectAsync(sendPromise)
               .toBeRejectedWithError('Conversation is closed.');
           expect(executeSpy).not.toHaveBeenCalled();
         });

      it('skips wasm inference if cancel() occurs while queued on executor mutex',
         async () => {
           let releaseMutex!: () => void;
           const holdPromise = mockMutexes.executor.acquireAndRun(
               () => new Promise<void>(r => {
                 releaseMutex = r;
               }));

           const conv1 = new Conversation(
               mockWasmConversation, mockWasmEngine, mockMutexes);
           const conv2 = new Conversation(
               mockWasmConversation, mockWasmEngine, mockMutexes);
           const conv3 = new Conversation(
               mockWasmConversation, mockWasmEngine, mockMutexes);

           const sendPromise = conv1.sendMessage('queued');
           const streamReader = conv2.sendMessageStream('queued').getReader();
           const readPromise = streamReader.read();
           const cancelReader = conv3.sendMessageStream('queued').getReader();
           const cancelReadPromise = cancelReader.read();
           await new Promise(r => setTimeout(r, 10));

           conv1.cancel();
           conv2.cancel();
           const readerCancelPromise = cancelReader.cancel();
           releaseMutex();
           await holdPromise;
           await readerCancelPromise;

           await expectAsync(sendPromise)
               .toBeRejectedWith(jasmine.objectContaining({
                 message: 'Task cancelled',
                 code: StatusCode.CANCELLED,
               }));
           await expectAsync(readPromise)
               .toBeRejectedWith(jasmine.objectContaining({
                 message: 'Task cancelled',
                 code: StatusCode.CANCELLED,
               }));
           expect((await cancelReadPromise).done).toBeTrue();
           expect(mockWasmConversation.sendMessage).not.toHaveBeenCalled();
           expect(mockWasmConversation.sendMessageAsync).not.toHaveBeenCalled();
         });

      it('preserves tools and automaticToolCalling when cloning a conversation',
         async () => {
           const engine = createTestEngine(Backend.CPU);
           const executeSpy =
               jasmine.createSpy('execute').and.resolveTo({answer: 42});
           const conversation = await engine.createConversation({
             tools: [{name: 'get_answer', execute: executeSpy}],
           });

           const mockClonedWasm = jasmine.createSpyObj(
               'WasmConversation', ['sendMessage', 'delete']);
           mockWasmConversation.clone.and.returnValue(mockClonedWasm);

           const cloned = await conversation.clone();
           const clonedResponses = [
             JSON.stringify({
               role: 'assistant',
               tool_calls: [{
                 type: 'function',
                 function: {name: 'get_answer', arguments: {}},
               }],
             }),
             JSON.stringify({role: 'assistant', content: 'The answer is 42.'}),
           ];
           mockClonedWasm.sendMessage.and.callFake(
               async () => clonedResponses.shift()!);

           const response = await cloned.sendMessage('what is the answer?');
           expect(response.content).toBe('The answer is 42.');
           expect(executeSpy).toHaveBeenCalledTimes(1);
         });
    });
  });

  const CPU_MODEL_PATH = '/models/tiny_gemma.litertlm';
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

  describe('ConversationConfig WASM C++ defaults', () => {
    it('produces identical effective C++ ConversationConfig values for no args, {}, and partial configs',
       async () => {
         if (!(await servesLiteRtLmFile(CPU_MODEL_PATH))) {
           pending('The local models are not served at /models.');
           return;
         }
         unloadLiteRtLm();
         const liteRtLm = await loadLiteRtLm('/wasm');
         const wasm = liteRtLm.liteRtLmWasm;

         const cpuEngine = await Engine.create({
           model: CPU_MODEL_PATH,
           backend: Backend.CPU,
           maxNumTokens: 128,
         });
         try {
           const internalEngine =
               (cpuEngine as unknown as {engine: WasmEngine}).engine;
           const defaultCfg = unwrapWasmResult(
               wasm.ConversationConfig.createDefault(internalEngine));
           const sessionCfg = wasm.SessionConfig.createDefault();
           const emptyCustomCfg =
               unwrapWasmResult(wasm.ConversationConfig.createCustom(
                   internalEngine, sessionCfg, undefined, undefined, undefined,
                   '', undefined));
           const partialSessionCfg = wasm.SessionConfig.createDefault();
           partialSessionCfg.setMaxOutputTokens(32);
           const partialCustomCfg =
               unwrapWasmResult(wasm.ConversationConfig.createCustom(
                   internalEngine, partialSessionCfg, undefined, undefined,
                   undefined,
                   JSON.stringify(
                       {messages: [{role: 'system', content: 'Hi'}]}),
                   undefined));
           const overriddenCustomCfg =
               unwrapWasmResult(wasm.ConversationConfig.createCustom(
                   internalEngine, sessionCfg, true, true, false, '',
                   {enableThinking: true, thinkingTokenBudget: 128}));
           const disabledThinkingCfg =
               unwrapWasmResult(wasm.ConversationConfig.createCustom(
                   internalEngine, sessionCfg, undefined, undefined, undefined,
                   '', {enableThinking: false, thinkingTokenBudget: -1}));
           const invalidThinkingResult = wasm.ConversationConfig.createCustom(
               internalEngine, sessionCfg, undefined, undefined, undefined, '',
               {enableThinking: true, thinkingTokenBudget: -2});
           expect(invalidThinkingResult).toBeInstanceOf(Error);
           expect((invalidThinkingResult as WasmError).code)
               .toBe(StatusCode.INVALID_ARGUMENT);
           try {
             const snapshot = (cfg: typeof defaultCfg) => ({
               constrainedDecodingEnabled: cfg.constrainedDecodingEnabled(),
               prefillPrefaceOnInit: cfg.prefillPrefaceOnInit(),
               filterChannelContentFromKvCache:
                   cfg.filterChannelContentFromKvCache(),
               enableRewinding: cfg.enableRewinding(),
               thinkingConfig: cfg.thinkingConfig(),
             });
             expect(snapshot(defaultCfg)).toEqual({
               constrainedDecodingEnabled: false,
               prefillPrefaceOnInit: false,
               filterChannelContentFromKvCache: true,
               enableRewinding: false,
               thinkingConfig: undefined,
             });
             expect(snapshot(emptyCustomCfg)).toEqual(snapshot(defaultCfg));
             expect(snapshot(partialCustomCfg)).toEqual(snapshot(defaultCfg));
             expect(snapshot(overriddenCustomCfg)).toEqual({
               constrainedDecodingEnabled: true,
               prefillPrefaceOnInit: true,
               filterChannelContentFromKvCache: false,
               enableRewinding: false,
               thinkingConfig: {enableThinking: true, thinkingTokenBudget: 128},
             });
             expect(disabledThinkingCfg.thinkingConfig()).toEqual({
               enableThinking: false,
               thinkingTokenBudget: -1,
             });
           } finally {
             defaultCfg.delete();
             emptyCustomCfg.delete();
             partialCustomCfg.delete();
             overriddenCustomCfg.delete();
             disabledThinkingCfg.delete();
             sessionCfg.delete();
             partialSessionCfg.delete();
           }
         } finally {
           await cpuEngine.close();
         }

         if ((await servesLiteRtLmFile(GPU_ARTISAN_MODEL_PATH)) &&
             (await waitForWebGpuAdapter())) {
           for (const [useAutosizedRingbuffers, expectedRewinding] of [
                    [false, true],
                    [true, false],
           ] as const) {
             const gpuEngine = await Engine.create({
               model: GPU_ARTISAN_MODEL_PATH,
               maxNumTokens: 128,
               backendConfig: {
                 use_autosized_ringbuffers: useAutosizedRingbuffers,
               },
             });
             try {
               const internalEngine =
                   (gpuEngine as unknown as {engine: WasmEngine}).engine;
               const defaultCfg = unwrapWasmResult(
                   wasm.ConversationConfig.createDefault(internalEngine));
               const sessionCfg = wasm.SessionConfig.createDefault();
               const customCfg =
                   unwrapWasmResult(wasm.ConversationConfig.createCustom(
                       internalEngine, sessionCfg, undefined, undefined,
                       undefined, '', undefined));
               try {
                 expect(defaultCfg.filterChannelContentFromKvCache())
                     .toBe(true);
                 expect(customCfg.filterChannelContentFromKvCache()).toBe(true);
                 expect(defaultCfg.enableRewinding()).toBe(expectedRewinding);
                 expect(customCfg.enableRewinding()).toBe(expectedRewinding);
               } finally {
                 defaultCfg.delete();
                 customCfg.delete();
                 sessionCfg.delete();
               }
             } finally {
               await gpuEngine.close();
             }
           }
         }
       },
       120_000);
  });

  describe('SamplerParameters WASM merge with the model sampler', () => {
    it('keeps the model values for the sampler fields that are not set',
       async () => {
         if (!(await servesLiteRtLmFile(CPU_MODEL_PATH))) {
           pending('The local models are not served at /models.');
           return;
         }
         unloadLiteRtLm();
         await loadLiteRtLm('/wasm');

         const cpuEngine = await Engine.create({
           model: CPU_MODEL_PATH,
           backend: Backend.CPU,
           maxNumTokens: 128,
         });
         try {
           const resolvedSampler = async (samplerParams?: SamplerParameters) => {
             const session = await cpuEngine.createSession({samplerParams});
             try {
               return session.config.samplerParams;
             } finally {
               await session.close();
             }
           };
           const model = await resolvedSampler(undefined);

           // Nothing set keeps the model sampler.
           expect(await resolvedSampler({})).toEqual(model);

           // One field set, without a type, keeps the others from the model.
           const temperatureOnly = await resolvedSampler({temperature: 0.25});
           expect(temperatureOnly.temperature).toBeCloseTo(0.25, 5);
           expect(temperatureOnly.k).toBe(model.k);
           expect(temperatureOnly.seed).toBe(model.seed);

           // A type set keeps the unset fields from the model, not 0.
           const topK = await resolvedSampler({type: SamplerType.TOP_K, k: 5});
           expect(topK.type).toBe(SamplerType.TOP_K);
           expect(topK.k).toBe(5);
           expect(topK.temperature).toBe(model.temperature);
           expect(topK.seed).toBe(model.seed);

           // All set overrides all.
           const allSet = await resolvedSampler({
             type: SamplerType.TOP_P,
             k: 3,
             p: 0.5,
             temperature: 0.25,
             seed: 7,
           });
           expect(allSet.type).toBe(SamplerType.TOP_P);
           expect(allSet.k).toBe(3);
           expect(allSet.p).toBeCloseTo(0.5, 5);
           expect(allSet.temperature).toBeCloseTo(0.25, 5);
           expect(allSet.seed).toBe(7);
         } finally {
           await cpuEngine.close();
         }
       },
       120_000);
  });

  describe('Conversation WASM sendMessageStream errors', () => {
    it('propagates C++ sendMessageAsync errors and keeps the conversation usable',
       async () => {
         if (!(await servesLiteRtLmFile(CPU_MODEL_PATH))) {
           pending('The local models are not served at /models.');
           return;
         }
         unloadLiteRtLm();
         await loadLiteRtLm('/wasm');

         const cpuEngine = await Engine.create({
           model: CPU_MODEL_PATH,
           backend: Backend.CPU,
           maxNumTokens: 128,
         });
         try {
           const conv = await cpuEngine.createConversation();
           try {
             // Non-object message: fails in Conversation::SendMessageAsync
             // (returned via StatusToVal).
             const nonObjectMessage = [] as unknown as Message;
             await expectAsync(
                 conv.sendMessageStream(nonObjectMessage).getReader().read())
                 .toBeRejectedWith(jasmine.objectContaining({
                   message: jasmine.stringMatching(/Message must be a JSON object/),
                   code: 'INVALID_ARGUMENT',
                 }));

             // Out-of-range blob_index: fails in ParseMessageJsonWithBlobs
             // (returned via StatusToJsError).
             const badBlobMessage = {
               role: 'user',
               content: [{type: 'image', blob_index: 99}],
             } as unknown as Message;
             await expectAsync(
                 conv.sendMessageStream(badBlobMessage).getReader().read())
                 .toBeRejectedWith(jasmine.objectContaining({
                   message: jasmine.stringMatching(/blob_index 99 is out of range/),
                   code: 'INVALID_ARGUMENT',
                 }));

             // A subsequent valid message on the same conversation should still
             // succeed.
             const followUp = await conv.sendMessage('hi');
             expect(followUp.role).toBe('assistant');
           } finally {
             await conv.close();
           }
         } finally {
           await cpuEngine.close();
         }
       },
       120_000);
  });
});
