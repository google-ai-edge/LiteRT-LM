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

import {attachAsyncDispose, attachDispose} from './disposable.js';

describe('disposable helpers', () => {
  it('attaches async dispose delegating to close() when symbol is defined',
     async () => {
       const sym = Symbol('asyncDispose');
       class Resource {
         closed = 0;
         async close(): Promise<void> {
           this.closed++;
         }
       }
       attachAsyncDispose(Resource, sym);

       const r = new Resource();
       const dispose = (r as unknown as Record<symbol, () => Promise<void>>)[sym];
       expect(typeof dispose).toBe('function');
       await dispose.call(r);
       expect(r.closed).toBe(1);
       expect(Object.prototype.hasOwnProperty.call(Resource.prototype, 'undefined'))
           .toBeFalse();
     });

  it('skips attaching async dispose when symbol is undefined', () => {
    class Resource {
      async close(): Promise<void> {}
    }
    attachAsyncDispose(Resource, undefined);

    expect(Object.prototype.hasOwnProperty.call(Resource.prototype, 'undefined'))
        .toBeFalse();
  });

  it('attaches sync dispose delegating to close() when symbol is defined',
     () => {
       const sym = Symbol('dispose');
       class Resource {
         closed = 0;
         close(): void {
           this.closed++;
         }
       }
       attachDispose(Resource, sym);

       const r = new Resource();
       const dispose = (r as unknown as Record<symbol, () => void>)[sym];
       expect(typeof dispose).toBe('function');
       dispose.call(r);
       expect(r.closed).toBe(1);
       expect(Object.prototype.hasOwnProperty.call(Resource.prototype, 'undefined'))
           .toBeFalse();
     });

  it('skips attaching sync dispose when symbol is undefined', () => {
    class Resource {
      close(): void {}
    }
    attachDispose(Resource, undefined);

    expect(Object.prototype.hasOwnProperty.call(Resource.prototype, 'undefined'))
        .toBeFalse();
  });
});
