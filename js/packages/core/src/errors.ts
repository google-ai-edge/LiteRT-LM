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
 * Canonical status codes returned by native LiteRT-LM operations (matching
 * `absl::StatusCode` names).
 */
export const StatusCode = {
  OK: 'OK',
  CANCELLED: 'CANCELLED',
  UNKNOWN: 'UNKNOWN',
  INVALID_ARGUMENT: 'INVALID_ARGUMENT',
  DEADLINE_EXCEEDED: 'DEADLINE_EXCEEDED',
  NOT_FOUND: 'NOT_FOUND',
  ALREADY_EXISTS: 'ALREADY_EXISTS',
  PERMISSION_DENIED: 'PERMISSION_DENIED',
  UNAUTHENTICATED: 'UNAUTHENTICATED',
  RESOURCE_EXHAUSTED: 'RESOURCE_EXHAUSTED',
  FAILED_PRECONDITION: 'FAILED_PRECONDITION',
  ABORTED: 'ABORTED',
  OUT_OF_RANGE: 'OUT_OF_RANGE',
  UNIMPLEMENTED: 'UNIMPLEMENTED',
  INTERNAL: 'INTERNAL',
  UNAVAILABLE: 'UNAVAILABLE',
  DATA_LOSS: 'DATA_LOSS',
} as const;

/** A canonical LiteRT-LM status code string. */
export type StatusCode = (typeof StatusCode)[keyof typeof StatusCode];

const STATUS_CODE_VALUES = new Set<string>(Object.values(StatusCode));

/** Returns true if `value` is a recognized `StatusCode`. */
export function isStatusCode(value: unknown): value is StatusCode {
  return typeof value === 'string' && STATUS_CODE_VALUES.has(value);
}

/**
 * Error thrown by native LiteRT-LM operations (both streaming and
 * non-streaming), carrying a typed `StatusCode`.
 */
export class LiteRtLmError extends Error {
  readonly code: StatusCode;

  constructor(message: string, code: StatusCode = StatusCode.UNKNOWN) {
    super(message);
    this.name = 'LiteRtLmError';
    this.code = code;
  }
}

/**
 * Converts a Wasm-returned `Error` into a `LiteRtLmError`, preserving the
 * original stack trace. Errors without a recognized `StatusCode` `code`
 * property fall back to `StatusCode.UNKNOWN`.
 */
export function wrapWasmError(error: Error): LiteRtLmError {
  if (error instanceof LiteRtLmError) {
    return error;
  }
  const rawCode = (error as {code?: unknown}).code;
  const code = isStatusCode(rawCode) ? rawCode : StatusCode.UNKNOWN;
  const wrapped = new LiteRtLmError(error.message, code);
  if (error.stack) {
    wrapped.stack = error.stack;
  }
  return wrapped;
}
