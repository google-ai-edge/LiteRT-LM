// Copyright 2026 The ODML Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Copies the model cache's Wasm module (an Emscripten ES module with the Wasm
// embedded) and its type declarations to dist/, since `tsc` only emits the
// TypeScript sources. `dist/model_cache/` imports it.

import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const packageDir = path.resolve(
    path.dirname(fileURLToPath(import.meta.url)), '..');
const srcDir = path.join(packageDir, 'src', 'model_cache', 'cpp');
const distDir = path.join(packageDir, 'dist', 'model_cache', 'cpp');

const files = ['model_cache_wasm.js', 'model_cache_wasm.d.ts'];

fs.mkdirSync(distDir, {recursive: true});
for (const file of files) {
  const srcPath = path.join(srcDir, file);
  if (!fs.existsSync(srcPath)) {
    console.warn(
        `[Build] ${srcPath} is missing; skipping. Build it with ` +
        'rebuild_oss_local_staging.sh or download it with ' +
        'scripts/download-wasm.js when available.');
    continue;
  }
  fs.copyFileSync(srcPath, path.join(distDir, file));
}
