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

import {isStatusCode, LiteRtLmError, StatusCode, wrapWasmError} from './errors.js';
import {unwrapWasmResult, WasmError} from './wasm_binding_types.js';

describe('LiteRtLmError and wrapWasmError', () => {
  it('constructs LiteRtLmError with typed StatusCode', () => {
    const err = new LiteRtLmError('bad input', StatusCode.INVALID_ARGUMENT);
    expect(err).toBeInstanceOf(Error);
    expect(err).toBeInstanceOf(LiteRtLmError);
    expect(err.name).toBe('LiteRtLmError');
    expect(err.message).toBe('bad input');
    expect(err.code).toBe(StatusCode.INVALID_ARGUMENT);
  });

  it('wraps Errors carrying a valid StatusCode into LiteRtLmError', () => {
    const raw = Object.assign(new Error('not enabled'), {
      code: StatusCode.FAILED_PRECONDITION,
    }) as WasmError;
    const wrapped = wrapWasmError(raw);
    expect(wrapped).toBeInstanceOf(LiteRtLmError);
    expect((wrapped as LiteRtLmError).code)
        .toBe(StatusCode.FAILED_PRECONDITION);
    expect(wrapped.message).toBe('not enabled');

    let caught: unknown;
    try {
      unwrapWasmResult(raw);
    } catch (e) {
      caught = e;
    }
    expect(caught).toBeInstanceOf(LiteRtLmError);
    expect((caught as LiteRtLmError).code).toBe(StatusCode.FAILED_PRECONDITION);
  });

  it('wraps Errors without a recognized StatusCode as StatusCode.UNKNOWN',
     () => {
       const plain = new Error('plain');
       const wrappedPlain = wrapWasmError(plain);
       expect(wrappedPlain).toBeInstanceOf(LiteRtLmError);
       expect(wrappedPlain.code).toBe(StatusCode.UNKNOWN);
       expect(wrappedPlain.message).toBe('plain');
       expect(wrappedPlain.stack).toBe(plain.stack);

       const unknownCode =
           Object.assign(new Error('weird'), {code: 'NOT_A_CODE'});
       const wrappedUnknown = wrapWasmError(unknownCode);
       expect(wrappedUnknown).toBeInstanceOf(LiteRtLmError);
       expect(wrappedUnknown.code).toBe(StatusCode.UNKNOWN);
       expect(wrappedUnknown.message).toBe('weird');
       expect(wrappedUnknown.stack).toBe(unknownCode.stack);
     });

  it('validates StatusCode values', () => {
    expect(isStatusCode('INVALID_ARGUMENT')).toBeTrue();
    expect(isStatusCode('CANCELLED')).toBeTrue();
    expect(isStatusCode('NOT_A_CODE')).toBeFalse();
    expect(isStatusCode(42)).toBeFalse();
  });
});
