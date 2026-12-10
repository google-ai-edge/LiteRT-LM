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

/**
 * Attaches `[Symbol.asyncDispose]` delegating to `close()` when
 * `Symbol.asyncDispose` is available in the current runtime.
 *
 * Runtimes without Explicit Resource Management (such as Safari) leave
 * `Symbol.asyncDispose` as `undefined`; a computed `[Symbol.asyncDispose]()`
 * class method would define a property literally named `"undefined"` on the
 * prototype.
 *
 * The symbol is resolved once when each class module is evaluated, so any
 * `Symbol.asyncDispose` polyfill (for example, `core-js`) must be loaded before
 * `@litert-lm/core` is imported.
 */
export function attachAsyncDispose(
    ctor: {prototype: {close(): Promise<void>}},
    symbol: symbol|undefined =
        typeof Symbol !== 'undefined' ? Symbol.asyncDispose : undefined): void {
  if (symbol) {
    Object.defineProperty(ctor.prototype, symbol, {
      value(this: {close(): Promise<void>}): Promise<void> {
        return this.close();
      },
      configurable: true,
      writable: true,
    });
  }
}

/**
 * Attaches `[Symbol.dispose]` delegating to `close()` when `Symbol.dispose` is
 * available in the current runtime.
 *
 * The symbol is resolved once when each class module is evaluated, so any
 * `Symbol.dispose` polyfill (for example, `core-js`) must be loaded before
 * `@litert-lm/core` is imported.
 */
export function attachDispose(
    ctor: {prototype: {close(): void}},
    symbol: symbol|undefined =
        typeof Symbol !== 'undefined' ? Symbol.dispose : undefined): void {
  if (symbol) {
    Object.defineProperty(ctor.prototype, symbol, {
      value(this: {close(): void}): void {
        this.close();
      },
      configurable: true,
      writable: true,
    });
  }
}
