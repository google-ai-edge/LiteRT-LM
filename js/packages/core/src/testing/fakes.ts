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

import type {ChatInterface} from '../orchestration/chat_interface.js';
import type {Conversation} from '../conversation.js';
import type {ConversationConfig, Message, MessageLike, SendMessageOptions} from '../conversation_config.js';
import type {Engine} from '../engine.js';
import type {EngineConfig} from '../engine_config.js';
import type {Session} from '../session.js';
import type {SessionConfig} from '../session_config.js';
import type {RecursiveRequired} from '../types.js';
import type {BenchmarkInfo} from '../wasm_binding_types.js';

/** Fake implementation of Conversation for testing. */
export class ConversationFake implements ChatInterface {
  history: Message[] = [];
  nextResponses: Message[] = [];
  sendOptionsHistory: Array<SendMessageOptions|undefined> = [];

  constructor(public initialHistory: Message[] = []) {
    this.history = [...initialHistory];
  }

  /**
   * Enqueues a message that the fake will return on the next call to
   * sendMessage or sendMessageStream. Can be called multiple times. Like
   * `Conversation`, a stream yields a message with a `finish_reason` as two
   * elements: the message without it, then the end of the turn.
   */
  queueResponse(message: Message) {
    this.nextResponses.push(message);
  }

  private popNextResponse(): Message {
    return this.nextResponses.shift() ??
        {role: 'assistant', content: 'hello from fake'};
  }

  private appendInput(message: MessageLike) {
    this.history.push(
        typeof message === 'string' ?
            {role: 'user', content: message} as Message :
            message);
  }

  async sendMessage(
      message: MessageLike, options?: SendMessageOptions): Promise<Message> {
    this.sendOptionsHistory.push(options);
    this.appendInput(message);
    const newMessage = this.popNextResponse();
    this.history.push(newMessage);
    return newMessage;
  }

  sendMessageStream(
      message: MessageLike,
      options?: SendMessageOptions): ReadableStream<Message> {
    this.sendOptionsHistory.push(options);
    this.appendInput(message);
    return new ReadableStream<Message>({
      start: (controller) => {
        const {finish_reason, executor_stats, ...newMessage} =
            this.popNextResponse();
        this.history.push(newMessage);
        controller.enqueue(newMessage);
        if (finish_reason != null) {
          controller.enqueue({
            role: 'assistant',
            finish_reason,
            executor_stats: executor_stats ?? null,
          });
        }
        controller.close();
      }
    });
  }

  /** @deprecated Use {@link sendMessageStream} instead. */
  sendMessageStreaming(
      message: MessageLike,
      options?: SendMessageOptions): ReadableStream<Message> {
    return options !== undefined ?
        this.sendMessageStream(message, options) :
        this.sendMessageStream(message);
  }

  getHistory(): Message[] {
    return [...this.history];
  }

  cancel() {}

  async close(): Promise<void> {}

  async getTokenCount(): Promise<number> {
    return this.history.length * 10;
  }

  async getBenchmarkInfo(): Promise<BenchmarkInfo> {
    return {
      initTimeInSecond: 0,
      lastPrefillTokensPerSecond: 0,
      lastPrefillTokenCount: 0,
      lastDecodeTokensPerSecond: 0,
      lastDecodeTokenCount: 0,
      timeToFirstTokenInSecond: 0,
      initToFirstTokenTimeInSecond: 0,
      maxNumTokens: 0,
      mtpRounds: 0,
      mtpDraftedTokens: 0,
      mtpAcceptedTokens: 0,
      mtpEmittedTokens: 0,
      plainDecodeSteps: 0,
    };
  }

  clone(): Conversation {
    const cloned = new ConversationFake([...this.history]);
    cloned.nextResponses = [...this.nextResponses];
    return cloned as unknown as Conversation;
  }
}

/** Fake implementation of Session for testing. */
export class SessionFake {
  inputsPrefilled: string[] = [];

  async runPrefill(inputs: string[]): Promise<void> {
    this.inputsPrefilled.push(...inputs);
  }

  async runDecode(): ReturnType<Session['runDecode']> {
    return {
      getTexts: () => ['decoded response'],
      close: () => {},
    } as Awaited<ReturnType<Session['runDecode']>>;
  }

  cancel() {}

  clone(): Session {
    const cloned = new SessionFake();
    cloned.inputsPrefilled = [...this.inputsPrefilled];
    return cloned as unknown as Session;
  }

  async close(): Promise<void> {}
}

/** Fake implementation of Engine for testing. */
export class EngineFake {
  readonly settings: RecursiveRequired<EngineConfig>;
  cachedSession = new SessionFake();
  cachedConversation = new ConversationFake();

  constructor(settings: EngineConfig) {
    this.settings = settings as RecursiveRequired<EngineConfig>;
  }

  static async create(engineConfig: EngineConfig, inputPromptAsHint = ''):
      Promise<Engine> {
    return new EngineFake(engineConfig) as unknown as Engine;
  }

  async createSession(sessionConfig: SessionConfig = {}): Promise<Session> {
    return this.cachedSession as unknown as Session;
  }

  async createConversation(config?: ConversationConfig): Promise<Conversation> {
    return this.cachedConversation as unknown as Conversation;
  }

  async close(): Promise<void> {}
}
