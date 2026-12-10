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

import {createWasmFileLocator} from './load.js';
import {loadLiteRtLm, unloadLiteRtLm} from './load_litertlm.js';

describe('createWasmFileLocator', () => {
  it('resolves .wasm relative to a root-relative loader script from another directory',
     () => {
       const locator = createWasmFileLocator(
           '/pkg/0.20.1/wasm/litertlm_wasm_internal.js',
           'http://localhost:8080/gen/worker.js');

       expect(locator.locateFile('litertlm_wasm_internal.wasm'))
           .toBe(
               'http://localhost:8080/pkg/0.20.1/wasm/' +
               'litertlm_wasm_internal.wasm');
     });

  it('resolves .wasm relative to a full cross-origin loader script URL', () => {
    const locator = createWasmFileLocator(
        'https://cdn.example.com/pkg/0.20.1/wasm/litertlm_wasm_internal.js',
        'http://localhost:8080/gen/worker.js');

    expect(locator.locateFile('litertlm_wasm_internal.wasm'))
        .toBe(
            'https://cdn.example.com/pkg/0.20.1/wasm/' +
            'litertlm_wasm_internal.wasm');
  });

  it('resolves .wasm relative to a relative loader script URL', () => {
    const locator = createWasmFileLocator(
        '../wasm/litertlm_wasm_internal.js',
        'http://localhost:8080/app/gen/worker.js');

    expect(locator.locateFile('litertlm_wasm_internal.wasm'))
        .toBe('http://localhost:8080/app/wasm/litertlm_wasm_internal.wasm');
  });

  it('resolves .wasm relative to a protocol-relative loader script URL', () => {
    const locator = createWasmFileLocator(
        // Avoid a literal leading double slash followed by a hostname so export
        // scanners do not mistake this protocol-relative URL for a repo path.
        '/' + '/cdn.example.com/wasm/litertlm_wasm_internal.js',
        'https://app.example.com/gen/worker.js');

    expect(locator.locateFile('litertlm_wasm_internal.wasm'))
        .toBe('https://cdn.example.com/wasm/litertlm_wasm_internal.wasm');
  });

  it('strips query parameters and fragments from the loader script URL', () => {
    const locator = createWasmFileLocator(
        '/pkg/wasm/litertlm_wasm_internal.js?v=123#section',
        'http://localhost:8080/gen/worker.js');

    expect(locator.locateFile('litertlm_wasm_internal.wasm'))
        .toBe('http://localhost:8080/pkg/wasm/litertlm_wasm_internal.wasm');
  });

  it('resolves a full loader script URL when baseUrl is a blob: URL', () => {
    const locator = createWasmFileLocator(
        'https://cdn.example.com/wasm/litertlm_wasm_internal.js',
        'blob:http://localhost:8080/550e8400-e29b-41d4-a716-446655440000');

    expect(locator.locateFile('litertlm_wasm_internal.wasm'))
        .toBe('https://cdn.example.com/wasm/litertlm_wasm_internal.wasm');
  });

  it('falls back to directory prefix when baseUrl is a blob: URL for a relative path',
     () => {
       const locator = createWasmFileLocator(
           '/pkg/wasm/litertlm_wasm_internal.js',
           'blob:http://localhost:8080/550e8400-e29b-41d4-a716-446655440000');

       expect(locator.locateFile('litertlm_wasm_internal.wasm'))
           .toBe('/pkg/wasm/litertlm_wasm_internal.wasm');
     });

  it('falls back to directory prefix when baseUrl is null for a relative path',
     () => {
       const locator = createWasmFileLocator(
           '/pkg/wasm/litertlm_wasm_internal.js?v=1', null);

       expect(locator.locateFile('litertlm_wasm_internal.wasm'))
           .toBe('/pkg/wasm/litertlm_wasm_internal.wasm');
     });

  it('falls back to bare filename when loader script has no directory and baseUrl is null',
     () => {
       const locator = createWasmFileLocator('litertlm_wasm_internal.js', null);

       expect(locator.locateFile('litertlm_wasm_internal.wasm'))
           .toBe('litertlm_wasm_internal.wasm');
     });

  it('defaults to the current browsing context base URL', () => {
    const locator =
        createWasmFileLocator('/pkg/0.20.1/wasm/litertlm_wasm_internal.js');

    expect(locator.locateFile('litertlm_wasm_internal.wasm'))
        .toBe(
            `${window.location.origin}/pkg/0.20.1/wasm/` +
            'litertlm_wasm_internal.wasm');
  });
});

describe('loadLiteRtLm path validation', () => {
  beforeEach(() => {
    unloadLiteRtLm();
  });

  afterEach(() => {
    unloadLiteRtLm();
  });

  it('rejects a direct .wasm path', async () => {
    await expectAsync(
        loadLiteRtLm('/wasm/litertlm_wasm_internal.wasm'))
        .toBeRejectedWithError(/Please load the `\.js` file/);
  });
});
