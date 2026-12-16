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

import {Message, MessageLike, SendMessageOptions} from '../conversation_config.js';
import {BenchmarkInfo} from '../wasm_binding_types.js';

/**
 * Interface representing standard chat interaction methods.
 */
export interface ChatInterface {
  sendMessage(
      message: MessageLike, options?: SendMessageOptions): Promise<Message>;
  /**
   * Streams the response. Chats that report how a turn ended do so in a last
   * element with `finish_reason` set and no content.
   *
   * Cancelling the returned stream calls `cancel()`, which leaves the chat
   * unusable afterwards.
   */
  sendMessageStream(
      message: MessageLike,
      options?: SendMessageOptions): ReadableStream<Message>;
  /**
   * @deprecated Use {@link sendMessageStream} instead. This alias will be
   *     removed in a future release. Implementations should delegate to
   *     `sendMessageStream()`.
   */
  sendMessageStreaming(
      message: MessageLike,
      options?: SendMessageOptions): ReadableStream<Message>;
  /**
   * Cancels any ongoing generation.
   *
   * Reusing the chat after cancelling an ongoing generation is not supported;
   * call `close()` instead.
   */
  cancel(): void;
  getHistory(): Message[]|Promise<Message[]>;
  getTokenCount(): Promise<number>;
  /**
   * Returns benchmark metrics for this chat.
   *
   * Requires `EngineConfig.benchmarkEnabled` to be `true`; rejects otherwise.
   */
  getBenchmarkInfo(): Promise<BenchmarkInfo>;
  /** Closes the chat and releases its native resources. Idempotent. */
  close(): Promise<void>;
  /**
   * Async disposal hook delegating to `close()`. Present at runtime only when
   * `Symbol.asyncDispose` is supported by the environment.
   */
  [Symbol.asyncDispose]?(): Promise<void>;
}
