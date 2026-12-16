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


import {AutoToolChat, Engine, type ModelCache} from '@litert-lm/core';

import {devHooks, LlmChatStateController} from './state_controller.js';
import {ModelLoaderService} from './stores/model_loader_service.js';

describe('LlmChatStateController', () => {
  let emitLoaderStatus: (msg: string) => void;
  let controller: LlmChatStateController;

  beforeEach(() => {
    window.localStorage.clear();
    devHooks.createModelLoader = (onUpdate, updateStatus, localDirService) => {
      emitLoaderStatus = updateStatus;
      return new ModelLoaderService(onUpdate, updateStatus, localDirService);
    };
    controller = createController();
  });

  function createController(): LlmChatStateController {
    return new LlmChatStateController({
      addController() {},
      removeController() {},
      requestUpdate() {},
      updateComplete: Promise.resolve(true),
    });
  }

  afterEach(() => {
    delete devHooks.createModelLoader;
    window.localStorage.clear();
  });

  it('asks the confirm handler for model loader confirmations', async () => {
    const confirmHandler = jasmine.createSpy().and.resolveTo(false);
    controller.confirmHandler = confirmHandler;
    const options = {title: 'Load model?', message: 'It is large.'};

    await expectAsync(controller.modelLoader.confirmAction(options))
        .toBeResolvedTo(false);
    expect(confirmHandler).toHaveBeenCalledWith(options);
  });

  it('shows an error status until the next load starts', () => {
    emitLoaderStatus('Failed to load model: out of memory');
    expect(controller.statusText).toBe('Failed to load model: out of memory');
    expect(controller.errorMessage).toBe('Failed to load model: out of memory');

    emitLoaderStatus('Loading cached weights (model.litertlm)...');
    expect(controller.statusText)
        .toBe('Loading cached weights (model.litertlm)...');
    expect(controller.errorMessage).toBeNull();
  });

  it('surfaces gated Hugging Face addRemoteModel and fetch errors in errorMessage',
     () => {
       const addError =
           'Failed to add model: Access denied (HTTP 401): this Hugging Face model may be gated or private and requires authentication or access approval. Sign in on Hugging Face to download the .litertlm file and load it via Upload or Local Folder.';
       emitLoaderStatus(addError);
       expect(controller.errorMessage).toBe(addError);

       const fetchError =
           'Failed to load model: Access denied (HTTP 401): this Hugging Face model may be gated or private and requires authentication or access approval. Sign in on Hugging Face to download the .litertlm file and load it via Upload or Local Folder.';
       emitLoaderStatus(fetchError);
       expect(controller.errorMessage).toBe(fetchError);
     });

  it('clears the error when the user starts a new conversation', async () => {
    emitLoaderStatus('Failed to load model: out of memory');

    await controller.chatSession.startNewConversation();

    expect(controller.statusText).toBe('Idle · Weights load on first message');
    expect(controller.errorMessage).toBeNull();
  });

  it('reopens the saved active conversation when connected', () => {
    window.localStorage.setItem(
        'litertlm-conversations-list',
        JSON.stringify(
            [{id: 'saved', title: 'Saved', createdAt: 1, modelPath: 'm'}]));
    window.localStorage.setItem(
        'litertlm-chat-history-saved',
        JSON.stringify([{role: 'user', text: 'Hi', senderName: 'User'}]));
    window.localStorage.setItem('litertlm-active-conv-id', 'saved');
    controller = createController();

    controller.hostConnected();

    expect(controller.chatSession.activeSavedConvId).toBe('saved');
  });

  it('closes active conversation and engine on disconnect and logs close errors',
     async () => {
       const convError = new Error('conv close failed');
       const engineError = new Error('engine close failed');
       const convClose =
           jasmine.createSpy('convClose').and.rejectWith(convError);
       const engineClose =
           jasmine.createSpy('engineClose').and.rejectWith(engineError);
       const consoleErrorSpy = spyOn(console, 'error');

       controller.chatSession.activeConversation = {
         close: convClose,
       } as unknown as AutoToolChat;
       controller.modelLoader.engine = {
         close: engineClose,
       } as unknown as Engine;

       controller.hostDisconnected();
       await Promise.resolve();

       expect(convClose).toHaveBeenCalledTimes(1);
       expect(engineClose).toHaveBeenCalledTimes(1);
       expect(controller.chatSession.activeConversation).toBeNull();
       expect(controller.modelLoader.engine).toBeNull();
       expect(consoleErrorSpy)
           .toHaveBeenCalledWith(
               '[LiteRT-LM] Failed to close conversation:', convError);
       expect(consoleErrorSpy)
           .toHaveBeenCalledWith(
               '[LiteRT-LM] Failed to close engine:', engineError);
     });

  it('restores uploaded local-model entries from cachedModels only after updateCacheSize',
     async () => {
       let triggerLoaderUpdate = () => {};
       const uploadedUrl = 'https://local-model/uploaded%20gemma.litertlm';
       const fakeModelCache: ModelCache = {
         name: 'litertlm-models',
         get: async () => undefined,
         put: async () => {},
         list: jasmine.createSpy('list').and.resolveTo([
           {key: uploadedUrl, url: uploadedUrl, size: 6_910_000_000},
         ]),
         delete: async () => true,
       };
       devHooks.createModelLoader = (onUpdate, updateStatus, localDirService) => {
         triggerLoaderUpdate = onUpdate;
         return new ModelLoaderService(
             onUpdate, updateStatus, localDirService, undefined, undefined,
             undefined, () => fakeModelCache);
       };
       controller = createController();
       expect(controller.settings.customModels).toEqual([]);

       controller.modelLoader.cachedModels.set(uploadedUrl, 6_910_000_000);
       // Routine UI updates (e.g. download progress ticks) must not run
       // cache-to-settings sync.
       triggerLoaderUpdate();
       expect(controller.settings.customModels).toEqual([]);

       await controller.modelLoader.updateCacheSize();

       expect(controller.settings.customModels).toEqual([{
         name: 'uploaded gemma',
         filename: 'uploaded gemma.litertlm',
         path: uploadedUrl,
         size: '6.91 GB',
       }]);
       const persisted = JSON.parse(
                             window.localStorage.getItem(
                                 'litertlm-chat-settings') ??
                             '{}') as {customModels?: unknown};
       expect(persisted.customModels).toEqual(controller.settings.customModels);
     });
});
