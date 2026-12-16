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

import {AudioContentPart, ContentPart, ExecutorStats, ImageContentPart, Message, MessageLike, SendMessageOptions, ThinkingConfig, ToolCall, ToolWithImplementation} from './conversation_config.js';
import {attachAsyncDispose} from './disposable.js';
import {LiteRtLmError, StatusCode, wrapWasmError} from './errors.js';
import {Mutex} from './mutex.js';
import {ChatInterface} from './orchestration/chat_interface.js';
import {createRecurringToolCallLimitError, DEFAULT_RECURRING_TOOL_CALL_LIMIT, ToolCallBatch} from './tool_calling.js';
import {JsonValue} from './types.js';
import {BenchmarkInfo, Conversation as WasmConversation, Engine as WasmEngine, unwrapWasmResult, WasmError, WasmThinkingConfig} from './wasm_binding_types.js';
import {assertWebGpuDeviceAlive, getWebGpuDeviceLostInfo, maybeWrapWebGpuDeviceLostError, WebGpuDeviceLostError} from './webgpu_device.js';

const BUSY_MESSAGE =
    'Conversation is busy. A generation is already in progress.';
const CLOSED_MESSAGE = 'Conversation is closed.';
const CANCELLED_MESSAGE = 'Task cancelled';

/**
 * Tool-calling configuration attached to a `Conversation`.
 */
export interface ConversationToolOptions {
  readonly tools: ReadonlyMap<string, ToolWithImplementation>;
  readonly automaticToolCalling: boolean;
}

/**
 * Manages a stateful multi-turn chat session with a LiteRT-LM model.
 *
 * Create instances via `Engine.createConversation()`. Supports single-shot
 * (`sendMessage`) and streaming (`sendMessageStream`) generation, prompt
 * template rendering, history inspection, cloning, and optional automatic tool
 * calling.
 */
export class Conversation implements ChatInterface {
  private isBusy = false;
  private isCancelled = false;
  private isClosed = false;

  constructor(
      private readonly conversation: WasmConversation,
      private readonly engine: WasmEngine,
      private readonly mutexes: {executor: Mutex},
      /**
       * Max vision tokens per image, passed to the image preprocessor. Should
       * match the engine's `maxVisionTokensPerImage` so images fit the
       * selected vision encoder signatures. 0 means no budget.
       */
      private readonly visualTokenBudget = 0,
      private readonly toolOptions?: ConversationToolOptions,
      private readonly webGpuDevice?: GPUDevice) {}

  private get automaticToolCalling(): boolean {
    return this.toolOptions?.automaticToolCalling ?? false;
  }

  private async sendMessageOnce(
      message: MessageLike,
      wasmThinkingConfig: WasmThinkingConfig|undefined): Promise<Message> {
    const {json, blobs} = await serializeMessage(message);
    let shouldWrapDeviceLoss = false;
    try {
      return await this.mutexes.executor.acquireAndRun(async () => {
        if (this.isClosed) {
          throw new Error(CLOSED_MESSAGE);
        }
        if (this.isCancelled) {
          throw new LiteRtLmError(CANCELLED_MESSAGE, StatusCode.CANCELLED);
        }
        assertWebGpuDeviceAlive(this.webGpuDevice);
        shouldWrapDeviceLoss = true;
        const resultStr = unwrapWasmResult(await this.conversation.sendMessage(
            json, blobs, this.visualTokenBudget, wasmThinkingConfig));
        return JSON.parse(resultStr) as Message;
      });
    } catch (e) {
      if (shouldWrapDeviceLoss) {
        throw await maybeWrapWebGpuDeviceLostError(this.webGpuDevice, e);
      }
      throw e;
    }
  }

  private async executeToolCalls(toolCalls: ToolCall[]):
      Promise<ContentPart[]> {
    const tools = this.toolOptions?.tools ??
        new Map<string, ToolWithImplementation>();
    return new ToolCallBatch(tools).executeAll(toolCalls);
  }

  /**
   * Sends a message to the LLM and returns its response, which also has the
   * turn's `finish_reason` and `executor_stats`.
   *
   * When automatic tool calling is enabled, any `tool_calls` returned by the
   * model are executed in parallel and sent back to the model until it
   * responds without tool calls (up to 25 rounds), and the returned response
   * is from the final round.
   */
  async sendMessage(
      message: MessageLike, options?: SendMessageOptions): Promise<Message> {
    if (this.isClosed) {
      throw new Error(CLOSED_MESSAGE);
    }
    if (this.isCancelled) {
      throw new LiteRtLmError(CANCELLED_MESSAGE, StatusCode.CANCELLED);
    }
    if (this.isBusy) {
      throw new Error(BUSY_MESSAGE);
    }
    const wasmThinkingConfig =
        resolveThinkingConfigForWasm(options?.thinkingConfig);
    assertWebGpuDeviceAlive(this.webGpuDevice);
    this.isBusy = true;
    try {
      if (!this.automaticToolCalling) {
        return await this.sendMessageOnce(message, wasmThinkingConfig);
      }

      let currentMessage = message;
      const limit = DEFAULT_RECURRING_TOOL_CALL_LIMIT;
      for (let iteration = 1; iteration <= limit; iteration++) {
        const response =
            await this.sendMessageOnce(currentMessage, wasmThinkingConfig);
        if (this.isCancelled) {
          throw new LiteRtLmError(CANCELLED_MESSAGE, StatusCode.CANCELLED);
        }
        if (this.isClosed) {
          throw new Error(CLOSED_MESSAGE);
        }
        if (response.tool_calls && response.tool_calls.length > 0) {
          if (iteration >= limit) {
            throw createRecurringToolCallLimitError();
          }
          const toolResponses =
              await this.executeToolCalls(response.tool_calls);
          if (this.isCancelled) {
            throw new LiteRtLmError(CANCELLED_MESSAGE, StatusCode.CANCELLED);
          }
          if (this.isClosed) {
            throw new Error(CLOSED_MESSAGE);
          }
          currentMessage = {role: 'tool', content: toolResponses};
          continue;
        }
        return response;
      }
      throw createRecurringToolCallLimitError();
    } finally {
      this.isBusy = false;
    }
  }

  /**
   * Sends a message to the LLM and returns a ReadableStream that yields
   * message chunks as they are generated. The last element of a turn that
   * ends has no content, only the turn's `finish_reason` and `executor_stats`.
   *
   * When automatic tool calling is enabled, `tool_calls` chunks are executed
   * automatically (not yielded) and only the final round emits the end-of-turn
   * element.
   *
   * Cancelling the returned stream (for example via `reader.cancel()` or
   * exiting a `for await...of` loop early) calls `cancel()`, which leaves this
   * `Conversation` unusable afterwards (see `cancel()`).
   */
  sendMessageStream(
      message: MessageLike,
      options?: SendMessageOptions): ReadableStream<Message> {
    if (this.isClosed) {
      throw new Error(CLOSED_MESSAGE);
    }
    if (this.isCancelled) {
      return new ReadableStream<Message>({
        start: (controller) => {
          controller.error(
              new LiteRtLmError(CANCELLED_MESSAGE, StatusCode.CANCELLED));
        },
      });
    }
    if (this.isBusy) {
      throw new Error(BUSY_MESSAGE);
    }
    const wasmThinkingConfig =
        resolveThinkingConfigForWasm(options?.thinkingConfig);
    this.isBusy = true;

    let isStreamCancelled = false;
    let hasErrored = false;
    return new ReadableStream<Message>({
      start: (controller) => {
        let shouldWrapDeviceLoss = false;
        const executeGeneration = async(): Promise<void> => {
          assertWebGpuDeviceAlive(this.webGpuDevice);
          let currentMessage = message;
          const limit = DEFAULT_RECURRING_TOOL_CALL_LIMIT;
          let iteration = 0;

          while (true) {
            iteration++;
            let toolCalls: ToolCall[] = [];
            // Keep the final chunk as a variable rather than emitting it
            // immediately. Otherwise, the `engine.waitUntilDone()` call that
            // drives execution could throw an error after the last chunk is
            // enqueued, or a subsequent tool-calling round may follow.
            let endOfTurn: Message|undefined;

            const {json, blobs} = await serializeMessage(currentMessage);
            await this.mutexes.executor.acquireAndRun(async () => {
              if (isStreamCancelled || hasErrored) return;
              if (this.isClosed) {
                throw new Error(CLOSED_MESSAGE);
              }
              if (this.isCancelled) {
                throw new LiteRtLmError(
                    CANCELLED_MESSAGE, StatusCode.CANCELLED);
              }
              assertWebGpuDeviceAlive(this.webGpuDevice);
              shouldWrapDeviceLoss = true;
              unwrapWasmResult(await this.conversation.sendMessageAsync(
                  json, blobs,
                  (chunk: string|null, isDone: boolean,
                   error: WasmError|null) => {
                    if (isStreamCancelled || hasErrored) return;
                    if (error) {
                      hasErrored = true;
                      this.isBusy = false;
                      const originalError = wrapWasmError(error);
                      const lostInfo =
                          getWebGpuDeviceLostInfo(this.webGpuDevice);
                      if (lostInfo) {
                        controller.error(new WebGpuDeviceLostError(
                            lostInfo, {cause: originalError}));
                      } else if (this.webGpuDevice) {
                        void maybeWrapWebGpuDeviceLostError(
                            this.webGpuDevice, originalError)
                            .then((wrapped) => {
                              if (!isStreamCancelled) {
                                controller.error(wrapped);
                              }
                            });
                      } else {
                        controller.error(originalError);
                      }
                      return;
                    }
                    if (!chunk) return;
                    if (isDone) {
                      endOfTurn = parseEndOfTurn(chunk);
                      return;
                    }
                    try {
                      const parsed = JSON.parse(chunk) as Message;
                      if (this.automaticToolCalling && parsed.tool_calls &&
                          parsed.tool_calls.length > 0) {
                        toolCalls = toolCalls.concat(parsed.tool_calls);
                        const cleanChunk = {...parsed};
                        delete cleanChunk.tool_calls;
                        if (cleanChunk.content || cleanChunk.channels) {
                          controller.enqueue(cleanChunk);
                        }
                      } else {
                        controller.enqueue(parsed);
                      }
                    } catch (e) {
                      hasErrored = true;
                      this.isBusy = false;
                      controller.error(e);
                    }
                  },
                  this.visualTokenBudget, wasmThinkingConfig));
              // Since we're using the synchronus execution manager in C++,
              // which lazily executes tasks, we must queue the message and call
              // waitUntilDone to start the execution concurrently while holding
              // the mutex lock.
              unwrapWasmResult(await this.engine.waitUntilDone());
              shouldWrapDeviceLoss = false;
            });

            if (isStreamCancelled || hasErrored) return;
            if (this.isCancelled) {
              hasErrored = true;
              this.isBusy = false;
              controller.error(
                  new LiteRtLmError(CANCELLED_MESSAGE, StatusCode.CANCELLED));
              return;
            }
            if (this.isClosed) {
              hasErrored = true;
              this.isBusy = false;
              controller.error(new Error(CLOSED_MESSAGE));
              return;
            }

            if (this.automaticToolCalling && toolCalls.length > 0) {
              if (iteration >= limit) {
                hasErrored = true;
                this.isBusy = false;
                controller.error(createRecurringToolCallLimitError());
                return;
              }
              const toolResponses = await this.executeToolCalls(toolCalls);
              if (isStreamCancelled || hasErrored) return;
              if (this.isCancelled) {
                hasErrored = true;
                this.isBusy = false;
                controller.error(
                    new LiteRtLmError(CANCELLED_MESSAGE, StatusCode.CANCELLED));
                return;
              }
              if (this.isClosed) {
                hasErrored = true;
                this.isBusy = false;
                controller.error(new Error(CLOSED_MESSAGE));
                return;
              }
              currentMessage = {role: 'tool', content: toolResponses};
              continue;
            }

            this.isBusy = false;
            if (endOfTurn) {
              controller.enqueue(endOfTurn);
            }
            controller.close();
            return;
          }
        };

        executeGeneration().catch(async (e) => {
          if (isStreamCancelled || hasErrored) return;
          hasErrored = true;
          this.isBusy = false;
          const wrapped = shouldWrapDeviceLoss ?
              await maybeWrapWebGpuDeviceLostError(this.webGpuDevice, e) :
              e;
          if (!isStreamCancelled) {
            controller.error(wrapped);
          }
        });
      },
      cancel: () => {
        isStreamCancelled = true;
        this.isBusy = false;
        this.cancel();
      }
    });
  }

  /**
   * @deprecated Use {@link sendMessageStream} instead. This alias will be
   *     removed in a future release.
   */
  sendMessageStreaming(
      message: MessageLike,
      options?: SendMessageOptions): ReadableStream<Message> {
    return options !== undefined ?
        this.sendMessageStream(message, options) :
        this.sendMessageStream(message);
  }

  /**
   * Sends a signal to cancel any current generation.
   *
   * Reusing a `Conversation` after cancelling an ongoing generation is not
   * supported: the underlying session is left in a cancelled state, and
   * subsequent `sendMessage()` or `sendMessageStream()` calls will fail
   * with `Task cancelled`. Call `close()` to release resources and create a
   * new `Conversation` instead. To continue from prior turns without
   * re-prefilling if a turn is cancelled, call `clone()` before starting the
   * turn.
   *
   * Note: This does not abort any in-progress tool calls natively. Tools that
   * affect state may still complete in the background eventually, but their
   * results will be discarded and not reported back to the model or the user.
   */
  cancel() {
    if (this.isClosed) return;
    this.isCancelled = true;
    this.conversation.cancelProcess();
  }

  async getHistory(): Promise<Message[]> {
    return this.mutexes.executor.acquireAndRun(() => {
      if (this.isClosed) {
        throw new Error(CLOSED_MESSAGE);
      }
      if (this.isCancelled) {
        throw new LiteRtLmError(CANCELLED_MESSAGE, StatusCode.CANCELLED);
      }
      const historyStr = this.conversation.getHistory();
      return JSON.parse(historyStr) as Message[];
    });
  }

  async getTokenCount(): Promise<number> {
    return this.mutexes.executor.acquireAndRun(() => {
      if (this.isClosed) {
        throw new Error(CLOSED_MESSAGE);
      }
      if (this.isCancelled) {
        throw new LiteRtLmError(CANCELLED_MESSAGE, StatusCode.CANCELLED);
      }
      return unwrapWasmResult(this.conversation.getTokenCount());
    });
  }

  /**
   * Renders `message` with the conversation's chat template for testing and
   * debugging without mutating the conversation state or KV cache.
   *
   * Returns the text that would be prefilled for this turn rather than the full
   * conversation prompt: for full-history templates on the first turn this
   * includes the preface, and on subsequent turns it is only the delta for
   * `message` plus the generation prompt.
   *
   * @param message The message to render.
   * @param extraContext Extra variables passed to the prompt template (for
   *     example, overriding keys such as `enable_thinking`).
   */
  async renderMessageIntoString(
      message: MessageLike,
      extraContext?: Record<string, JsonValue>): Promise<string> {
    if (this.isClosed) {
      throw new Error(CLOSED_MESSAGE);
    }
    if (this.isCancelled) {
      throw new LiteRtLmError(CANCELLED_MESSAGE, StatusCode.CANCELLED);
    }
    const {json, blobs} = await serializeMessage(message);
    const extraContextJson = extraContext ? JSON.stringify(extraContext) : '';
    return this.mutexes.executor.acquireAndRun(() => {
      if (this.isClosed) {
        throw new Error(CLOSED_MESSAGE);
      }
      if (this.isCancelled) {
        throw new LiteRtLmError(CANCELLED_MESSAGE, StatusCode.CANCELLED);
      }
      return unwrapWasmResult(this.conversation.renderMessageIntoString(
          json, blobs, extraContextJson));
    });
  }

  /**
   * Renders the conversation's preface with the chat template for testing and
   * debugging without mutating the conversation state or KV cache.
   */
  async renderPrefaceIntoString(extraContext?: Record<string, JsonValue>):
      Promise<string> {
    if (this.isClosed) {
      throw new Error(CLOSED_MESSAGE);
    }
    if (this.isCancelled) {
      throw new LiteRtLmError(CANCELLED_MESSAGE, StatusCode.CANCELLED);
    }
    const extraContextJson = extraContext ? JSON.stringify(extraContext) : '';
    return this.mutexes.executor.acquireAndRun(() => {
      if (this.isClosed) {
        throw new Error(CLOSED_MESSAGE);
      }
      if (this.isCancelled) {
        throw new LiteRtLmError(CANCELLED_MESSAGE, StatusCode.CANCELLED);
      }
      return unwrapWasmResult(
          this.conversation.renderPrefaceIntoString(extraContextJson));
    });
  }

  /**
   * Returns benchmark metrics for this conversation.
   *
   * Requires `EngineConfig.benchmarkEnabled` to be `true`; rejects otherwise.
   * Allowed after `cancel()` (until `close()`) since reading stored benchmark
   * stats does not schedule native session tasks.
   */
  async getBenchmarkInfo(): Promise<BenchmarkInfo> {
    return this.mutexes.executor.acquireAndRun(() => {
      if (this.isClosed) {
        throw new Error(CLOSED_MESSAGE);
      }
      return unwrapWasmResult(this.conversation.getBenchmarkInfo());
    });
  }

  /**
   * Clones the conversation. The cloned conversation will be independent of the
   * original conversation, including the history, state, etc.
   */
  async clone(): Promise<Conversation> {
    if (this.isClosed) {
      throw new Error(CLOSED_MESSAGE);
    }
    if (this.isCancelled) {
      throw new LiteRtLmError(CANCELLED_MESSAGE, StatusCode.CANCELLED);
    }
    if (this.isBusy) {
      throw new Error(BUSY_MESSAGE);
    }
    assertWebGpuDeviceAlive(this.webGpuDevice);
    this.isBusy = true;
    try {
      let shouldWrapDeviceLoss = false;
      try {
        return await this.mutexes.executor.acquireAndRun(() => {
          if (this.isClosed) {
            throw new Error(CLOSED_MESSAGE);
          }
          if (this.isCancelled) {
            throw new LiteRtLmError(CANCELLED_MESSAGE, StatusCode.CANCELLED);
          }
          assertWebGpuDeviceAlive(this.webGpuDevice);
          shouldWrapDeviceLoss = true;
          const wasmClonedConversation =
              unwrapWasmResult(this.conversation.clone());
          return new Conversation(
              wasmClonedConversation, this.engine, this.mutexes,
              this.visualTokenBudget, this.toolOptions, this.webGpuDevice);
        });
      } catch (e) {
        if (shouldWrapDeviceLoss) {
          throw await maybeWrapWebGpuDeviceLostError(this.webGpuDevice, e);
        }
        throw e;
      }
    } finally {
      this.isBusy = false;
    }
  }

  /** Closes the conversation and releases its native resources. Idempotent. */
  async close(): Promise<void> {
    await this.mutexes.executor.acquireAndRun(() => {
      if (this.isClosed) return;
      this.isClosed = true;
      this.conversation.delete();
    });
  }

  /**
   * Async disposal hook delegating to `close()`. Attached at runtime only when
   * `Symbol.asyncDispose` is supported by the environment.
   */
  declare [Symbol.asyncDispose]: () => Promise<void>;
}

attachAsyncDispose(Conversation);

interface SerializedMessage {
  json: string;
  blobs: Uint8Array[];
}

/**
 * Parses the final chunk of a turn into the stream's last element. A malformed
 * one is dropped rather than failing a turn that already completed.
 */
function parseEndOfTurn(json: string): Message|undefined {
  let parsed: unknown;
  try {
    parsed = JSON.parse(json);
  } catch (e) {
    parsed = undefined;
  }
  if (!isJsonObject(parsed) || typeof parsed['finish_reason'] !== 'string') {
    console.warn('Invalid end-of-turn message:', json);
    return undefined;
  }
  const executorStats = parsed['executor_stats'];
  return {
    ...parsed,
    role: typeof parsed['role'] === 'string' ? parsed['role'] : 'assistant',
    executor_stats:
        isJsonObject(executorStats) ? executorStats as ExecutorStats : null,
  } as Message;
}

function isJsonObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

async function serializeMessage(messageLike: MessageLike):
    Promise<SerializedMessage> {
  const blobs: Uint8Array[] = [];
  const message = await toWireMessage(messageLike, blobs);
  return {json: JSON.stringify(message), blobs};
}

function toMessage(messageLike: MessageLike): Message {
  if (typeof messageLike === 'string') {
    return {role: 'user', content: messageLike};
  }
  return messageLike;
}

const MAX_INT32 = 2147483647;

/**
 * Validates and normalizes `thinkingConfig` into the Wasm representation,
 * applying defaults (`enableThinking: true`, `thinkingTokenBudget: -1`) when
 * `thinkingConfig` is provided, or returning `undefined` when omitted.
 */
export function resolveThinkingConfigForWasm(
    thinkingConfig: ThinkingConfig|undefined): WasmThinkingConfig|undefined {
  if (thinkingConfig === undefined) {
    return undefined;
  }
  if (thinkingConfig === null || typeof thinkingConfig !== 'object' ||
      Array.isArray(thinkingConfig)) {
    throw new LiteRtLmError(
        'thinkingConfig must be an object.', StatusCode.INVALID_ARGUMENT);
  }
  const enableThinking = thinkingConfig.enableThinking ?? true;
  if (typeof enableThinking !== 'boolean') {
    throw new LiteRtLmError(
        `thinkingConfig.enableThinking must be a boolean, but got ${
            String(enableThinking)}.`,
        StatusCode.INVALID_ARGUMENT);
  }
  const thinkingTokenBudget = thinkingConfig.thinkingTokenBudget ?? -1;
  if (typeof thinkingTokenBudget !== 'number' ||
      !Number.isInteger(thinkingTokenBudget) || thinkingTokenBudget < -1 ||
      thinkingTokenBudget > MAX_INT32) {
    throw new LiteRtLmError(
        `thinkingConfig.thinkingTokenBudget must be a 32-bit integer >= -1 ` +
            `(-1 for unlimited, 0 for disabled, or > 0 for max thinking ` +
            `tokens), but got ${String(thinkingTokenBudget)}.`,
        StatusCode.INVALID_ARGUMENT);
  }
  return {enableThinking, thinkingTokenBudget};
}

/**
 * Returns `message` without `finish_reason` and `executor_stats`, which
 * describe a response and are never sent back to the model.
 */
export function withoutEndOfTurnFields(message: Message): Message {
  if (!('finish_reason' in message) && !('executor_stats' in message)) {
    return message;
  }
  const result = {...message};
  delete result.finish_reason;
  delete result.executor_stats;
  return result;
}

/**
 * Converts a message to the JSON-serializable form expected by the C++
 * Conversation. Binary image and audio `data` is extracted into `blobs` and
 * referenced by `blob_index`, while string `data` (already base64-encoded) is
 * passed as `blob`.
 */
async function toWireMessage(
    messageLike: MessageLike, blobs: Uint8Array[]): Promise<Message> {
  const message = withoutEndOfTurnFields(toMessage(messageLike));
  if (!Array.isArray(message.content)) {
    return message;
  }
  const content: ContentPart[] = [];
  for (const part of message.content) {
    if ((part.type !== 'image' && part.type !== 'audio') || !('data' in part) ||
        part.data === undefined) {
      content.push(part);
      continue;
    }
    const {data, ...rest} = part as ImageContentPart | AudioContentPart;
    if (typeof data === 'string') {
      content.push({...rest, 'blob': data} as unknown as ContentPart);
      continue;
    }
    const bytes = await toUint8Array(data);
    const blobIndex = blobs.length;
    blobs.push(bytes);
    content.push({...rest, 'blob_index': blobIndex} as unknown as ContentPart);
  }
  return {...message, content};
}

async function toUint8Array(data: Uint8Array|ArrayBuffer|Blob):
    Promise<Uint8Array> {
  if (data instanceof Blob) {
    return new Uint8Array(await data.arrayBuffer());
  }
  if (data instanceof ArrayBuffer) {
    return new Uint8Array(data);
  }
  return data;
}
