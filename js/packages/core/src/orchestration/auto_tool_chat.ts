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

import {Conversation} from '../conversation.js';
import {ContentPart, ConversationConfig, Message, MessageLike, SendMessageOptions, ToolCall, ToolWithImplementation, WebMcpTool} from '../conversation_config.js';
import {attachAsyncDispose} from '../disposable.js';
import {Engine} from '../engine.js';
import {createRecurringToolCallLimitError, DEFAULT_RECURRING_TOOL_CALL_LIMIT, normalizeTools, ToolCallBatch, ToolProgressEvent} from '../tool_calling.js';
import {BenchmarkInfo} from '../wasm_binding_types.js';

import {ChatInterface} from './chat_interface.js';

export {type ToolWithImplementation} from '../conversation_config.js';
export {type ToolProgressEvent} from '../tool_calling.js';

const BUSY_MESSAGE =
    'Conversation is busy. A generation is already in progress.';
const CLOSED_MESSAGE = 'Conversation is closed.';

/**
 * Options for configuring an AutoToolChat.
 */
export interface AutoToolChatOptions {
  engine: Engine;
  config?: ConversationConfig;
  tools?: Array<ToolWithImplementation|WebMcpTool>;
  recurringToolCallLimit?: number;
  onToolProgress?: (event: ToolProgressEvent) => void;
}

/**
 * Wraps a `Conversation` and automatically executes tools for the model.
 *
 * For most use cases, pass `tools` directly to `engine.createConversation()`
 * instead—`Conversation` supports automatic tool calling out of the box.
 * `AutoToolChat` is kept for backwards compatibility and as an example of
 * building custom tool-calling or agentic orchestration on top of
 * `Conversation` (with `automaticToolCalling: false`).
 *
 * Tools are called in parallel, but the model waits for all of them to
 * finish before being woken up again.
 */
export class AutoToolChat implements ChatInterface {
  private baseConversation: Conversation|null = null;
  private isBusy = false;
  private isCancelled = false;
  private isClosed = false;
  private readonly tools: Map<string, ToolWithImplementation>;
  private nextToolCallId = 1;
  private currentBatch: ToolCallBatch|null = null;

  constructor(private readonly options: AutoToolChatOptions) {
    if (options.config?.preface?.tools &&
        options.config.preface.tools.length > 0) {
      throw new Error(
          'AutoToolChat handles tools itself. Do not provide tools via ConversationConfig.preface.tools.');
    }
    if (options.config?.tools && options.config.tools.length > 0) {
      throw new Error(
          'AutoToolChat handles tools itself. Do not provide tools via ConversationConfig.tools.');
    }

    const {executableTools} =
        normalizeTools(options.tools ?? [], /* requireExecute= */ true);
    this.tools = executableTools;
  }

  private async getConversation(): Promise<Conversation> {
    if (this.isClosed) {
      throw new Error(CLOSED_MESSAGE);
    }
    if (!this.baseConversation) {
      const config: ConversationConfig =
          this.options.config ? {...this.options.config} : {};
      if (config.preface && 'tools' in config.preface) {
        const prefaceCopy = {...config.preface};
        delete prefaceCopy.tools;
        config.preface = prefaceCopy;
      }
      if (this.tools.size > 0) {
        // Pass only the tool declarations to `Conversation` and disable its
        // built-in tool loop so `AutoToolChat` drives execution itself.
        config.tools = Array.from(this.tools.values()).map(t => {
          const {execute, ...rest} = t;
          return rest;
        });
      } else {
        delete config.tools;
      }
      config.automaticToolCalling = false;
      const conversation = await this.options.engine.createConversation(config);
      if (this.isClosed) {
        await conversation.close();
        throw new Error(CLOSED_MESSAGE);
      }
      this.baseConversation = conversation;
    }
    return this.baseConversation;
  }

  /**
   * Sends a message and runs tool calls until the model responds without
   * one. Returns that last response, with its `finish_reason` and
   * `executor_stats`.
   */
  async sendMessage(
      message: MessageLike, options?: SendMessageOptions): Promise<Message> {
    if (this.isClosed) {
      throw new Error(CLOSED_MESSAGE);
    }
    if (this.isBusy) {
      throw new Error(BUSY_MESSAGE);
    }
    this.isBusy = true;
    this.isCancelled = false;

    try {
      const conversation = await this.getConversation();
      let currentMessage = message;
      const recurringToolCallLimit =
          this.options.recurringToolCallLimit ?? DEFAULT_RECURRING_TOOL_CALL_LIMIT;
      let iteration = 0;

      while (iteration < recurringToolCallLimit) {
        iteration++;
        const responseMsg = options !== undefined ?
            await conversation.sendMessage(currentMessage, options) :
            await conversation.sendMessage(currentMessage);

        if (responseMsg.tool_calls && responseMsg.tool_calls.length > 0) {
          const toolResponses =
              await this.executeToolCalls(responseMsg.tool_calls);
          if (this.isCancelled) {
            throw new Error('Conversation cancelled');
          }
          // Feed back as a tool message
          currentMessage = {role: 'tool', content: toolResponses};
          continue;
        }
        return responseMsg;
      }
      throw createRecurringToolCallLimitError();
    } finally {
      this.isBusy = false;
    }
  }

  /**
   * Streams the responses of every round, without their tool calls. Only the
   * last round ends the turn, so the other rounds' end-of-turn elements are
   * dropped and the stream ends with the last round's.
   *
   * Cancelling the returned stream calls `cancel()`, which leaves this
   * `AutoToolChat` unusable afterwards (see `cancel()`).
   */
  sendMessageStream(
      message: MessageLike,
      options?: SendMessageOptions): ReadableStream<Message> {
    if (this.isClosed) {
      throw new Error(CLOSED_MESSAGE);
    }
    if (this.isBusy) {
      throw new Error(BUSY_MESSAGE);
    }
    this.isBusy = true;
    this.isCancelled = false;

    let isStreamCancelled = false;
    return new ReadableStream<Message>({
      start: (controller) => {
        let currentMessage = message;
        let iteration = 0;
        const recurringToolCallLimit =
            this.options.recurringToolCallLimit ??
            DEFAULT_RECURRING_TOOL_CALL_LIMIT;


        const executeIteration = async(): Promise<void> => {
          if (iteration >= recurringToolCallLimit) {
            this.isBusy = false;
            controller.error(createRecurringToolCallLimitError());
            return;
          }
          iteration++;
          let toolCalls: ToolCall[] = [];
          let endOfRound: Message|undefined;

          try {
            const conversation = await this.getConversation();
            const stream = options !== undefined ?
                conversation.sendMessageStream(currentMessage, options) :
                conversation.sendMessageStream(currentMessage);

            for await (const chunk of stream) {
              if (isStreamCancelled || this.isCancelled) {
                // Because we break out of the loop early, the underlying
                // iterator automatically invokes stream.cancel()
                break;
              }

              if (chunk.finish_reason != null) {
                endOfRound = chunk;
              } else if (chunk.tool_calls && chunk.tool_calls.length > 0) {
                toolCalls = toolCalls.concat(chunk.tool_calls);
                // Omit the tool_calls property before enqueuing to the user
                const cleanValue = {...chunk};
                delete cleanValue.tool_calls;
                if (cleanValue.content) {  // only enqueue if there's content
                                           // besides tool_calls
                  controller.enqueue(cleanValue);
                }
              } else {
                controller.enqueue(chunk);
              }
            }
          } catch (e) {
            this.isBusy = false;
            controller.error(e);
            return;
          }

          if (isStreamCancelled || this.isCancelled) return;

          if (toolCalls.length > 0) {
            const toolResponses = await this.executeToolCalls(toolCalls);
            if (isStreamCancelled || this.isCancelled) return;
            currentMessage = {role: 'tool', content: toolResponses};
            await executeIteration();
            return;
          }

          this.isBusy = false;
          if (endOfRound) {
            controller.enqueue(endOfRound);
          }
          controller.close();
        };

        executeIteration().catch((e) => {
          if (isStreamCancelled || this.isCancelled) return;
          this.isBusy = false;
          controller.error(e);
        });
      },
      cancel: () => {
        isStreamCancelled = true;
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
   * Cancels the current generation.
   *
   * Reusing an `AutoToolChat` after cancelling an ongoing generation is not
   * supported: cancelling delegates to the underlying `Conversation.cancel()`,
   * leaving it unusable. Call `close()` and create a new instance instead.
   *
   * Note: This does not abort any in-progress tool calls natively. Tools that
   * affect state may still complete in the background eventually, but their
   * results will be discarded and not reported back to the model or the user.
   */
  cancel() {
    if (this.isClosed) return;
    this.isCancelled = true;
    if (this.currentBatch) {
      this.currentBatch.cancel();
    }
    if (this.baseConversation) {
      this.baseConversation.cancel();
    }
  }

  async getHistory(): Promise<Message[]> {
    const conversation = await this.getConversation();
    return conversation.getHistory();
  }

  async getTokenCount(): Promise<number> {
    const conversation = await this.getConversation();
    return conversation.getTokenCount();
  }

  async getBenchmarkInfo(): Promise<BenchmarkInfo> {
    const conversation = await this.getConversation();
    return conversation.getBenchmarkInfo();
  }

  /** Closes the chat and releases its native resources. Idempotent. */
  async close(): Promise<void> {
    this.isClosed = true;
    const conversation = this.baseConversation;
    this.baseConversation = null;
    if (conversation) {
      await conversation.close();
    }
  }

  /**
   * Async disposal hook delegating to `close()`. Attached at runtime only when
   * `Symbol.asyncDispose` is supported by the environment.
   */
  declare [Symbol.asyncDispose]: () => Promise<void>;

  private async executeToolCalls(toolCalls: ToolCall[]):
      Promise<ContentPart[]> {
    this.currentBatch = new ToolCallBatch(
        this.tools, this.options.onToolProgress, () => this.nextToolCallId++);
    try {
      return await this.currentBatch.executeAll(toolCalls);
    } finally {
      this.currentBatch = null;
    }
  }
}

attachAsyncDispose(AutoToolChat);
