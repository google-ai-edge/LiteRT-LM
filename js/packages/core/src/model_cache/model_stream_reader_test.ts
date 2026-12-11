/**
 * @license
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

import {ModelStreamReader} from './model_stream_reader.js';
import {buildTestLitertlm, ControlledSource, readAll, streamOf} from './testing/fakes.js';

const MODEL_URL = '/testdata/test_embedding_external_weights.litertlm';

describe('ModelStreamReader', () => {
  let model: Uint8Array<ArrayBuffer>;

  beforeAll(async () => {
    const response = await fetch(MODEL_URL);
    expect(response.ok).toBeTrue();
    model = new Uint8Array(await response.arrayBuffer());
  });

  it('splits a model stream into header and section streams across small chunks', async () => {
    const reader = await ModelStreamReader.open(
      streamOf(model, 97),
      model.length,
    );

    expect(reader.sections.length).toBeGreaterThan(1);
    expect(reader.header).toEqual(
      model.subarray(0, reader.sections[0].beginOffset),
    );
    for (const section of reader.sections) {
      const bytes = await readAll(await reader.streamNextSection());
      expect(bytes).toEqual(
        model.subarray(section.beginOffset, section.endOffset),
      );
    }
    expect(await reader.finish()).toBe(model.length);
  });

  it('mixes skipping and streaming sections and passes stream callbacks through', async () => {
    const reader = await ModelStreamReader.open(streamOf(model, 4096));
    let onPieceBytes = 0;
    let beforeCloseCalled = false;

    await reader.skipNextSection();
    const second = reader.sections[1];
    const secondBytes = await readAll(
      await reader.streamNextSection({
        onPiece: (piece) => {
          onPieceBytes += piece.length;
        },
        beforeClose: () => {
          beforeCloseCalled = true;
        },
      }),
    );
    for (let i = 2; i < reader.sections.length; i++) {
      await reader.skipNextSection();
    }

    expect(secondBytes).toEqual(
      model.subarray(second.beginOffset, second.endOffset),
    );
    expect(onPieceBytes).toBe(second.endOffset - second.beginOffset);
    expect(beforeCloseCalled).toBeTrue();
    expect(await reader.finish()).toBe(model.length);
  });

  it('fails the section stream when beforeClose throws', async () => {
    const reader = await ModelStreamReader.open(streamOf(model));
    const stream = await reader.streamNextSection({
      beforeClose: () => {
        throw new Error('hash mismatch');
      },
    });

    await expectAsync(readAll(stream)).toBeRejectedWithError('hash mismatch');
  });

  it('rejects non-zero padding between sections', async () => {
    const corrupted = buildTestLitertlm(
      [
        {begin: 256, end: 260, data: new Uint8Array([1, 2, 3, 4])},
        {begin: 272, end: 276, data: new Uint8Array([5, 6, 7, 8])},
      ],
      276,
    );
    corrupted[265] = 1;

    const reader = await ModelStreamReader.open(streamOf(corrupted));
    await reader.skipNextSection();
    await expectAsync(reader.skipNextSection()).toBeRejectedWithError(
      /data outside its sections/,
    );
  });

  it('rejects non-zero trailing padding in finish()', async () => {
    const withTrailing = new Uint8Array(model.length + 16);
    withTrailing.set(model);
    withTrailing[model.length + 3] = 1;

    const reader = await ModelStreamReader.open(streamOf(withTrailing));
    for (let i = 0; i < reader.sections.length; i++) {
      await reader.skipNextSection();
    }

    await expectAsync(reader.finish()).toBeRejectedWithError(
      /data outside its sections/,
    );
  });

  it('rejects finishing early or reading past the last section', async () => {
    const reader = await ModelStreamReader.open(streamOf(model));

    await expectAsync(reader.finish()).toBeRejectedWithError(
      /section\(s\) remaining/,
    );
    for (let i = 0; i < reader.sections.length; i++) {
      await reader.skipNextSection();
    }
    await expectAsync(reader.skipNextSection()).toBeRejectedWithError(
      /All sections/,
    );
    await expectAsync(reader.streamNextSection()).toBeRejectedWithError(
      /All sections/,
    );
    expect(await reader.finish()).toBe(model.length);
  });

  it('cancels the source stream if open() fails', async () => {
    const source = new ControlledSource();
    source.enqueue(new Uint8Array(64));

    await expectAsync(ModelStreamReader.open(source.stream)).toBeRejected();

    expect(source.cancelled).toBeTrue();
  });

  it('rejects reading or finishing before the current section stream finishes', async () => {
    const reader = await ModelStreamReader.open(streamOf(model));
    const firstStream = await reader.streamNextSection();

    await expectAsync(reader.skipNextSection()).toBeRejectedWithError(
      /out of sync|unfinished/,
    );
    await expectAsync(reader.streamNextSection()).toBeRejectedWithError(
      /out of sync|unfinished/,
    );
    await expectAsync(reader.finish()).toBeRejectedWithError(
      /out of sync|unfinished/,
    );

    await readAll(firstStream);
    for (let i = 1; i < reader.sections.length; i++) {
      await reader.skipNextSection();
    }
    expect(await reader.finish()).toBe(model.length);
  });

  it('does not corrupt state if called while a zero-byte section stream is open', async () => {
    const synthetic = buildTestLitertlm([
      {begin: 256, end: 256},
      {begin: 256, end: 260, data: new Uint8Array([1, 2, 3, 4])},
    ]);
    const reader = await ModelStreamReader.open(streamOf(synthetic));
    const emptyStream = await reader.streamNextSection();

    await expectAsync(reader.skipNextSection()).toBeRejectedWithError(
      /out of sync/,
    );

    expect((await readAll(emptyStream)).length).toBe(0);
    expect(await readAll(await reader.streamNextSection())).toEqual(
      new Uint8Array([1, 2, 3, 4]),
    );
    expect(await reader.finish()).toBe(synthetic.length);
  });

  it('rejects overlapping calls on a trailing zero-byte section', async () => {
    const synthetic = buildTestLitertlm([{begin: 256, end: 256}], 256);
    const reader = await ModelStreamReader.open(streamOf(synthetic), 256);
    let beforeCloseCalled = false;

    const streaming = reader.streamNextSection({
      beforeClose: () => {
        beforeCloseCalled = true;
      },
    });
    const finishing = reader.finish();

    await expectAsync(finishing).toBeRejectedWithError(/out of sync/);
    expect((await readAll(await streaming)).length).toBe(0);
    expect(beforeCloseCalled).toBeTrue();
    expect(await reader.finish()).toBe(256);
  });

  it('enforces expectedSize in finish() for truncated or oversized trailing padding', async () => {
    const truncated = buildTestLitertlm(
      [{begin: 256, end: 260, data: new Uint8Array([1, 2, 3, 4])}],
      264,
    );
    const shortReader = await ModelStreamReader.open(streamOf(truncated), 270);
    await shortReader.skipNextSection();
    await expectAsync(shortReader.finish()).toBeRejectedWithError(
      /ended after 264 bytes, expected 270/,
    );

    const oversized = buildTestLitertlm(
      [{begin: 256, end: 260, data: new Uint8Array([1, 2, 3, 4])}],
      300,
    );
    const longReader = await ModelStreamReader.open(
      streamOf(oversized, 8),
      264,
    );
    await longReader.skipNextSection();
    await expectAsync(longReader.finish()).toBeRejectedWithError(
      /exceeded its expected size of 264 bytes/,
    );
  });
});
