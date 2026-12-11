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

import {Mutex} from './mutex.js';
import {Session} from './session.js';
import {Backend, EmscriptenVector, SamplerParameters, SessionConfig as WasmSessionConfig, Session as WasmSession} from './wasm_binding_types.js';

describe('Session', () => {
  let mockWasmSession: jasmine.SpyObj<WasmSession>;
  let mockWasmSessionConfig: jasmine.SpyObj<WasmSessionConfig>;
  let mockMutexes: {executor: Mutex};

  beforeEach(() => {
    mockWasmSessionConfig = jasmine.createSpyObj('WasmSessionConfig', [
      'delete', 'getAudioModalityEnabled', 'getVisionModalityEnabled',
      'getMutableSamplerParams', 'getStopTokenIds', 'getStartTokenId',
      'getNumOutputCandidates', 'getSamplerBackend',
      'getApplyPromptTemplateInSession', 'getUseExternalSampler',
      'getMaxOutputTokens', 'getSpeculativeDecodingConfig'
    ]);
    mockWasmSessionConfig.getAudioModalityEnabled.and.returnValue(false);
    mockWasmSessionConfig.getVisionModalityEnabled.and.returnValue(false);

    const dummySamplerParams: SamplerParameters = {
      type: () => ({value: 0}),
      k: () => 40,
      p: () => 0.95,
      temperature: () => 0.8,
      seed: () => 0,
      setType: () => {},
      setK: () => {},
      setP: () => {},
      setTemperature: () => {},
      setSeed: () => {},
    };
    mockWasmSessionConfig.getMutableSamplerParams.and.returnValue(dummySamplerParams);

    const dummyStopTokenIds: EmscriptenVector<EmscriptenVector<number>> = {
      size: () => 0,
      get: () => ({
        size: () => 0,
        get: () => 0,
        push_back: () => {},
        delete: () => {}
      } as EmscriptenVector<number>),
      push_back: () => {},
      delete: () => {},
    };
    mockWasmSessionConfig.getStopTokenIds.and.returnValue(dummyStopTokenIds);

    mockWasmSessionConfig.getStartTokenId.and.returnValue(1);
    mockWasmSessionConfig.getNumOutputCandidates.and.returnValue(1);
    mockWasmSessionConfig.getSamplerBackend.and.returnValue({value: Backend.CPU});
    mockWasmSessionConfig.getApplyPromptTemplateInSession.and.returnValue(false);
    mockWasmSessionConfig.getUseExternalSampler.and.returnValue(false);
    mockWasmSessionConfig.getMaxOutputTokens.and.returnValue(1024);
    mockWasmSessionConfig.getSpeculativeDecodingConfig.and.returnValue(
        {mode: undefined, lenience: undefined});

    mockWasmSession = jasmine.createSpyObj('WasmSession', [
      'getSessionConfig', 'runPrefill', 'runDecode', 'cancelProcess',
      'delete', 'clone'
    ]);
    mockWasmSession.getSessionConfig.and.returnValue(mockWasmSessionConfig);

    mockMutexes = {executor: new Mutex()};
  });

  it('clones session properly and allows independent prefill and decode execution', async () => {
    const session = new Session(mockWasmSession, mockMutexes);
    const mockClonedWasmSession = jasmine.createSpyObj('WasmSession', [
      'getSessionConfig', 'runPrefill', 'runDecode', 'cancelProcess',
      'delete', 'clone'
    ]);
    mockClonedWasmSession.getSessionConfig.and.returnValue(
        mockWasmSessionConfig);
    mockWasmSession.clone.and.returnValue(mockClonedWasmSession);

    const cloned = await session.clone();
    expect(cloned).toBeDefined();
    expect(mockWasmSession.clone).toHaveBeenCalled();

    mockClonedWasmSession.runPrefill.and.returnValue(Promise.resolve());
    await cloned.runPrefill(['test prefill on clone']);
    expect(mockClonedWasmSession.runPrefill)
        .toHaveBeenCalledWith(['test prefill on clone']);

    const mockResponses = jasmine.createSpyObj('WasmResponses', ['getTexts', 'delete']);
    const dummyTexts: EmscriptenVector<string> = {
      size: () => 1,
      get: (i: number) => 'cloned decoded text',
      push_back: () => {},
      delete: () => {},
    };
    mockResponses.getTexts.and.returnValue(dummyTexts);
    mockClonedWasmSession.runDecode.and.returnValue(Promise.resolve(mockResponses));

    const responses = await cloned.runDecode();
    expect(responses.getTexts()).toEqual(['cloned decoded text']);
    expect(mockClonedWasmSession.runDecode).toHaveBeenCalled();
  });

  it('throws an error when cloning a busy session', async () => {
    const session = new Session(mockWasmSession, mockMutexes);
    let finishPrefill: () => void = () => {};
    mockWasmSession.runPrefill.and.returnValue(new Promise<void>(resolve => {
      finishPrefill = resolve;
    }));

    const p = session.runPrefill(['long prefill']);
    await expectAsync(session.clone()).toBeRejectedWithError(/Session is busy/);
    finishPrefill();
    await p;
  });

  it('throws errors returned by Wasm', async () => {
    const session = new Session(mockWasmSession, mockMutexes);
    const prefillError = new Error('prefill failed');
    mockWasmSession.runPrefill.and.returnValue(Promise.resolve(prefillError));
    await expectAsync(session.runPrefill(['test']))
        .toBeRejectedWith(prefillError);

    const decodeError = new Error('decode failed');
    mockWasmSession.runDecode.and.returnValue(Promise.resolve(decodeError));
    await expectAsync(session.runDecode()).toBeRejectedWith(decodeError);

    const cloneError = new Error('clone failed');
    mockWasmSession.clone.and.returnValue(cloneError);
    await expectAsync(session.clone()).toBeRejectedWith(cloneError);

    // The session is not left busy.
    mockWasmSession.runPrefill.and.returnValue(Promise.resolve());
    await expectAsync(session.runPrefill(['test'])).toBeResolved();
  });

  it('closes session and responses idempotently', async () => {
    const session = new Session(mockWasmSession, mockMutexes);
    const mockResponses =
        jasmine.createSpyObj('WasmResponses', ['getTexts', 'delete']);
    mockWasmSession.runDecode.and.resolveTo(mockResponses);

    const responses = await session.runDecode();
    responses.close();
    responses.close();
    expect(mockResponses.delete).toHaveBeenCalledTimes(1);

    await session.close();
    await session.close();
    expect(mockWasmSession.delete).toHaveBeenCalledTimes(1);
  });

  it('rejects operations and no-ops cancel() after close()', async () => {
    const session = new Session(mockWasmSession, mockMutexes);
    const mockResponses =
        jasmine.createSpyObj('WasmResponses', ['getTexts', 'delete']);
    mockWasmSession.runDecode.and.resolveTo(mockResponses);

    const responses = await session.runDecode();
    responses.close();
    expect(() => responses.getTexts()).toThrowError('Responses is closed.');
    expect(mockResponses.getTexts).not.toHaveBeenCalled();

    await session.close();
    session.cancel();
    expect(mockWasmSession.cancelProcess).not.toHaveBeenCalled();
    await expectAsync(session.runPrefill(['hi']))
        .toBeRejectedWithError('Session is closed.');
    await expectAsync(session.runDecode())
        .toBeRejectedWithError('Session is closed.');
    await expectAsync(session.clone())
        .toBeRejectedWithError('Session is closed.');
    expect(mockWasmSession.runPrefill).not.toHaveBeenCalled();
    expect(mockWasmSession.clone).not.toHaveBeenCalled();
  });

  it('supports Symbol.asyncDispose on Session and Symbol.dispose on Responses when available',
     async () => {
       if (!Symbol.dispose || !Symbol.asyncDispose) {
         pending('Symbol.dispose / Symbol.asyncDispose not supported');
         return;
       }
       const session = new Session(mockWasmSession, mockMutexes);
       const mockResponses =
           jasmine.createSpyObj('WasmResponses', ['getTexts', 'delete']);
       mockWasmSession.runDecode.and.resolveTo(mockResponses);

       const responses = await session.runDecode();
       responses[Symbol.dispose]();
       expect(mockResponses.delete).toHaveBeenCalledTimes(1);
       await session[Symbol.asyncDispose]();
       expect(mockWasmSession.delete).toHaveBeenCalledTimes(1);
     });
});
