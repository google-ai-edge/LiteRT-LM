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

import './chat_app';

import {LlmChatStateController} from '../state_controller.js';
import {ChatSessionStore} from '../stores/chat_session_store.js';
import {LocalDirectoryService} from '../stores/local_directory_service.js';
import {ModelLoaderService} from '../stores/model_loader_service.js';
import {MODELS, SettingsStore} from '../stores/settings_store.js';
import {wcagContrastRatio} from '../testing/contrast_util.js';
import {LitertLmChatApp} from './chat_app.js';
import {CODE_VARIANT_STORAGE_KEY, LitertCodeDialog} from './code_snippet_dialog.js';
import {CustomDropdown} from './custom_dropdown.js';

interface TestableChatApp {
  state: LlmChatStateController;
}

describe('litert-lm-chat-app', () => {
  let element: LitertLmChatApp;
  let mockState: jasmine.SpyObj<LlmChatStateController>;
  let mockChatSession: jasmine.SpyObj<ChatSessionStore>;
  let mockSettings: jasmine.SpyObj<SettingsStore>;
  let mockModelLoader: jasmine.SpyObj<ModelLoaderService>;
  let mockLocalDirService: jasmine.SpyObj<LocalDirectoryService>;

  let mockClipboardWriteText: jasmine.Spy;

  beforeEach(async () => {
    // Mock clipboard
    if (!navigator.clipboard) {
      Object.assign(navigator, {
        clipboard: {
          writeText: () => Promise.resolve(),
        },
      });
    }
    mockClipboardWriteText = spyOn(navigator.clipboard, 'writeText')
                                 .and.returnValue(Promise.resolve());

    // Minimal state mock to prevent child components from crashing during render
    mockChatSession = jasmine.createSpyObj('ChatSessionStore', [
      'startNewConversation',
      'selectConversation',
      'deleteConversation',
      'undoDeleteConversation',
      'dismissDeletedConversation',
    ]);
    mockChatSession.isGenerating = false;
    mockChatSession.messages = [];
    mockChatSession.conversationsList = [];
    mockChatSession.activeSavedConvId = null;
    mockChatSession.deletedConversation = null;

    mockSettings = jasmine.createSpyObj('SettingsStore', ['saveSettings']);
    mockSettings.selectedModelPath = 'path/to/model.bin';
    mockSettings.contextLength = 2048;
    mockSettings.maxOutputTokens = 512;
    mockSettings.temperature = 0.7;
    mockSettings.topP = 0.9;
    mockSettings.topK = 40;
    mockSettings.samplerType = 'greedy';
    mockSettings.enableThinking = false;
    mockSettings.thinkingTokenBudget = -1;
    mockSettings.enableSpeculativeDecoding = false;
    mockSettings.systemPrompt = '';
    mockSettings.disabledTools = [];
    mockSettings.textBackend = 'gpu';
    mockSettings.visionBackend = 'gpu';
    mockSettings.audioBackend = 'gpu';
    mockSettings.textPrecision = 'default';
    mockSettings.visionPrecision = 'default';
    mockSettings.audioPrecision = 'default';
    mockSettings.useAutosizedRingbuffers = true;
    mockSettings.customModels = [];
    mockSettings.localDirModels = [];

    mockLocalDirService = jasmine.createSpyObj('LocalDirectoryService', [
      'mountDirectory',
      'scanDirectory',
      'getFile',
    ]);
    mockLocalDirService.isAuthorized = false;
    (mockLocalDirService as any).isSupported = false;

    mockModelLoader = jasmine.createSpyObj('ModelLoaderService', [
      'loadModelWeights',
    ]);
    mockModelLoader.cachedModels = new Map<string, number>();
    mockModelLoader.downloadProgresses = new Map<string, number>();
    mockModelLoader.downloadSpeeds = new Map<string, string>();
    mockModelLoader.isModelLoading = false;
    mockModelLoader.engine = null;
    mockModelLoader.metricLoadTime = '-';

    mockState = {
      chatSession: mockChatSession,
      settings: mockSettings,
      modelLoader: mockModelLoader,
      localDirService: mockLocalDirService,
      statusText: 'Ready',
      addHost: jasmine.createSpy('addHost'),
      removeHost: jasmine.createSpy('removeHost'),
      requestUpdate: jasmine.createSpy('requestUpdate'),
      storage: window.localStorage,
    } as unknown as jasmine.SpyObj<LlmChatStateController>;

    element = document.createElement('litert-lm-chat-app');
    // Inject mock state
    ((element as unknown) as TestableChatApp).state = mockState;

    document.body.appendChild(element);
    await element.updateComplete;
  });

  afterEach(() => {
    if (element) {
      element.remove();
    }
  });

  it('renders header and container', () => {
    const header = element.shadowRoot!.querySelector('header');
    expect(header).toBeTruthy();
    expect(header!.querySelector('h1')!.textContent!.trim()).toBe('LiteRT-LM Web Chat');

    const appContainer = element.shadowRoot!.querySelector('.app-container');
    expect(appContainer).toBeTruthy();
  });

  it('toggles sidebar drawer and manages inert/aria-expanded state', async () => {
    const initiallyOpen = window.innerWidth > 768;
    expect(element.isSidebarOpen).toBe(initiallyOpen);

    const toggleBtn = element.shadowRoot!.querySelector('#btn-toggle-sidebar') as HTMLButtonElement;
    const sidebar = element.shadowRoot!.querySelector('.sidebar') as HTMLElement;
    expect(toggleBtn.getAttribute('aria-expanded')).toBe(String(initiallyOpen));

    toggleBtn.click();
    await element.updateComplete;

    expect(element.isSidebarOpen).toBe(!initiallyOpen);
    expect(toggleBtn.getAttribute('aria-expanded')).toBe(String(!initiallyOpen));
    expect(sidebar.hasAttribute('inert')).toBe(initiallyOpen);

    toggleBtn.click();
    await element.updateComplete;
    expect(element.isSidebarOpen).toBe(initiallyOpen);

    // Click overlay to close when open
    if (element.isSidebarOpen) {
      const overlay = element.shadowRoot!.querySelector('.sidebar-overlay') as HTMLElement;
      overlay.click();
      await element.updateComplete;
      expect(element.isSidebarOpen).toBeFalse();
      expect(sidebar.hasAttribute('inert')).toBeTrue();
    }
  });

  it('toggles learn more drawer', async () => {
    expect(element.isLearnMoreOpen).toBeFalse();

    const toggleBtn = element.shadowRoot!.querySelector('#btn-toggle-learn-more') as HTMLButtonElement;
    toggleBtn.click();
    await element.updateComplete;

    expect(element.isLearnMoreOpen).toBeTrue();

    // Click overlay to close
    const overlay = element.shadowRoot!.querySelector('.sidebar-right-overlay') as HTMLElement;
    overlay.click();
    await element.updateComplete;

    expect(element.isLearnMoreOpen).toBeFalse();
  });

  it('handles preview-html event and opens preview overlay', async () => {
    expect(element.isPreviewOpen).toBeFalse();

    const chatWindow = element.shadowRoot!.querySelector('litert-chat-window')!;
    expect(chatWindow).toBeTruthy();

    // Dispatch the custom preview event
    chatWindow.dispatchEvent(new CustomEvent('preview-html', {
      detail: { base64Code: 'PGgxPkhlbGxvPC9oMT4=' }, // "<h1>Hello</h1>"
      bubbles: true,
      composed: true,
    }));
    await element.updateComplete;

    expect(element.isPreviewOpen).toBeTrue();

    const iframe = element.shadowRoot!.querySelector('#preview-iframe') as HTMLIFrameElement;
    expect(iframe).toBeTruthy();
    expect(iframe.srcdoc).toContain('<h1>Hello</h1>');
    expect(iframe.getAttribute('sandbox')).toContain('allow-scripts');
    expect((iframe as HTMLIFrameElement & {csp?: string}).csp).toBeFalsy();

    // Close preview
    const closeBtn = element.shadowRoot!.querySelector('#btn-close-preview') as HTMLButtonElement;
    closeBtn.click();
    await element.updateComplete;

    expect(element.isPreviewOpen).toBeFalse();
    expect(iframe.srcdoc).toBe('');
    expect(iframe.getAttribute('sandbox')).toContain('allow-scripts');
    expect((iframe as HTMLIFrameElement & {csp?: string}).csp).toBeFalsy();
  });

  it('traps Tab focus across shadow roots inside Learn More drawer and restores inner shadow trigger focus on Escape',
     async () => {
       const toggleBtn = element.shadowRoot!.querySelector(
                             '#btn-toggle-learn-more') as HTMLButtonElement;
       toggleBtn.click();
       await element.updateComplete;
       const learnMore =
           element.shadowRoot!.querySelector('litert-learn-more')!;
       await learnMore.updateComplete;

       const closeBtn = learnMore.shadowRoot!.querySelector(
                            '.btn-dismiss-right-drawer') as HTMLButtonElement;
       await new Promise<void>(
           resolve => requestAnimationFrame(() => resolve()));
       expect(learnMore.shadowRoot!.activeElement).toBe(closeBtn);
       const links = Array.from(
           learnMore.shadowRoot!.querySelectorAll<HTMLAnchorElement>('a[href]'));
       const lastLink = links[links.length - 1]!;

       lastLink.focus();
       lastLink.dispatchEvent(new KeyboardEvent(
           'keydown', {key: 'Tab', bubbles: true, composed: true}));
       expect(learnMore.shadowRoot!.activeElement).toBe(closeBtn);

       closeBtn.dispatchEvent(new KeyboardEvent(
           'keydown',
           {key: 'Tab', shiftKey: true, bubbles: true, composed: true}));
       expect(learnMore.shadowRoot!.activeElement).toBe(lastLink);

       window.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape'}));
       await element.updateComplete;
       expect(element.isLearnMoreOpen).toBeFalse();
       expect(element.shadowRoot!.activeElement).toBe(toggleBtn);
     });

  it('cancels an open confirmation dialog when removed', async () => {
    const confirmPromise = mockState.confirmHandler!({
      title: 'Clear all cached models?',
      message: 'Delete all downloaded weights?',
    });
    await element.updateComplete;

    element.remove();

    expect(await confirmPromise).toBeFalse();
  });

  it('focuses Cancel by default in confirmation dialog and renders Undo toast on conversation delete',
     async () => {
       const confirmPromise = mockState.confirmHandler!({
         title: 'Reset Model Config?',
         message: 'Reset parameters?',
         confirmLabel: 'Reset Defaults',
         danger: true,
       });
       await element.updateComplete;
       await new Promise<void>(
           resolve => requestAnimationFrame(() => resolve()));

       const cancelBtn = element.shadowRoot!.querySelector(
                             '#btn-confirm-cancel') as HTMLButtonElement;
       expect(cancelBtn).toBeTruthy();
       expect(element.shadowRoot!.activeElement).toBe(cancelBtn);

       cancelBtn.click();
       const confirmed = await confirmPromise;
       expect(confirmed).toBeFalse();

       mockChatSession.deletedConversation = {
         meta: {
           id: 'c1',
           title: 'Deleted Chat',
           createdAt: 1,
           modelPath: 'path/to/model.bin',
         },
         index: 0,
         messages: [],
         wasActive: false,
       };
       element.requestUpdate();
       await element.updateComplete;

       const toastEl =
           element.shadowRoot!.querySelector('.undo-toast') as HTMLElement;
       expect(toastEl).toBeTruthy();
       expect(toastEl.getAttribute('role')).toBe('status');
       expect(toastEl.getAttribute('aria-live')).toBe('polite');
       const undoBtn = element.shadowRoot!.querySelector(
                           '#btn-undo-delete') as HTMLButtonElement;
       expect(undoBtn).toBeTruthy();
       const sidebarEl = element.shadowRoot!.querySelector('litert-sidebar')!;
       sidebarEl.dispatchEvent(new CustomEvent(
           'conversation-deleted', {bubbles: true, composed: true}));
       await element.updateComplete;
       await new Promise<void>(
           resolve => requestAnimationFrame(() => resolve()));
       expect(element.shadowRoot!.activeElement).toBe(undoBtn);

       undoBtn.click();
       expect(mockChatSession.undoDeleteConversation).toHaveBeenCalled();

       // Verify auto-dismiss restores focus out of the removed toast
       mockChatSession.deletedConversation = {
         meta: {
           id: 'c2',
           title: 'Auto Dismiss Chat',
           createdAt: 2,
           modelPath: 'path/to/model.bin',
         },
         index: 0,
         messages: [],
         wasActive: false,
       };
       element.requestUpdate();
       await element.updateComplete;
       const undoBtn2 = element.shadowRoot!.querySelector(
                            '#btn-undo-delete') as HTMLButtonElement;
       undoBtn2.focus();
       expect(element.shadowRoot!.activeElement).toBe(undoBtn2);

       mockChatSession.deletedConversation = null;
       element.requestUpdate();
       await element.updateComplete;
       const newChatBtn = sidebarEl.shadowRoot!.querySelector(
           '.new-chat-item .conv-select-btn') as HTMLElement;
       if (element.isSidebarOpen && newChatBtn) {
         expect(sidebarEl.shadowRoot!.activeElement).toBe(newChatBtn);
       }
     });

  it('displays Generating state in unified composer model chip while streaming',
     async () => {
       mockChatSession.isGenerating = true;
       element.requestUpdate();
       const chatWindow =
           element.shadowRoot!.querySelector('litert-chat-window')!;
       chatWindow.requestUpdate();
       await element.updateComplete;
       await chatWindow.updateComplete;

       const stateEl = chatWindow.shadowRoot!.querySelector(
                           '.model-pill-state') as HTMLElement;
       const dotEl = chatWindow.shadowRoot!.querySelector(
                         '.model-pill-dot') as HTMLElement;
       expect(stateEl.textContent!.trim()).toBe('Generating');
       expect(dotEl.classList).toContain('generating');
     });

  it('defaults theme mode to system and cycles through manual overrides back to system',
     async () => {
       window.localStorage.removeItem('litertlm-theme-mode');
       window.localStorage.removeItem('litertlm-theme');
       element.remove();
       element = document.createElement('litert-lm-chat-app');
       ((element as unknown) as TestableChatApp).state = mockState;
       document.body.appendChild(element);
       await element.updateComplete;

       const themeBtn = element.shadowRoot!.querySelector(
                            '#btn-toggle-theme') as HTMLButtonElement;
       expect(themeBtn.getAttribute('title')).toContain('Theme: System');

       themeBtn.click();
       await element.updateComplete;
       const firstOverride = window.localStorage.getItem('litertlm-theme-mode');
       expect(firstOverride === 'light' || firstOverride === 'dark').toBeTrue();
       expect(document.documentElement.getAttribute('data-theme'))
           .toBe(firstOverride);

       themeBtn.click();
       await element.updateComplete;
       const secondOverride =
           window.localStorage.getItem('litertlm-theme-mode');
       expect(secondOverride === 'light' || secondOverride === 'dark')
           .toBeTrue();
       expect(secondOverride).not.toBe(firstOverride);
       expect(document.documentElement.getAttribute('data-theme'))
           .toBe(secondOverride);

       themeBtn.click();
       await element.updateComplete;
       expect(window.localStorage.getItem('litertlm-theme-mode')).toBeNull();
       expect(themeBtn.getAttribute('title')).toContain('Theme: System');
       window.localStorage.removeItem('litertlm-theme-mode');
     });

  it('renders clean brand header without redundant chip and sets aria-selected on composer options',
     async () => {
       expect(element.shadowRoot!.querySelector('.header-badge')).toBeNull();
       expect(element.shadowRoot!.querySelector('header h1')!.textContent!.trim())
           .toBe('LiteRT-LM Web Chat');

       const chatWindow =
           element.shadowRoot!.querySelector('litert-chat-window')!;
       const sidebar =
           element.shadowRoot!.querySelector('litert-sidebar')!;
       await chatWindow.updateComplete;
       await sidebar.updateComplete;
       expect(sidebar.shadowRoot!.querySelector('#runtime-backend-badge'))
           .toBeNull();
       expect(
           chatWindow.shadowRoot!.querySelector('#composer-model-backend-note'))
           .toBeNull();

       mockSettings.visionBackend = 'cpu';
       chatWindow.requestUpdate();
       sidebar.requestUpdate();
       await chatWindow.updateComplete;
       await sidebar.updateComplete;
       expect(
           sidebar.shadowRoot!.querySelector('#runtime-backend-badge')!
               .textContent!.trim())
           .toBe('WebGPU · CPU');
       expect(
           chatWindow.shadowRoot!.querySelector('#composer-model-backend-note')!
               .textContent)
           .toContain('WebGPU · CPU');
       expect(
           chatWindow.shadowRoot!
               .querySelector<HTMLButtonElement>('#btn-composer-model')!
               .getAttribute('title'))
           .toContain('WebGPU · CPU');

       mockSettings.selectedModelPath =
           'https://example.com/gemma-3-1b-it.litertlm';
       mockSettings.textBackend = 'cpu';
       mockSettings.audioBackend = 'cpu';
       chatWindow.requestUpdate();
       sidebar.requestUpdate();
       await chatWindow.updateComplete;
       await sidebar.updateComplete;
       expect(
           sidebar.shadowRoot!.querySelector('#runtime-backend-badge')!
               .textContent!.trim())
           .toBe('CPU');

       // Switching back to a -gpu.litertlm model treats Text as GPU -> mixed
       mockSettings.selectedModelPath = MODELS[0]!.path;
       mockSettings.visionBackend = 'gpu';
       mockSettings.audioBackend = 'gpu';
       mockSettings.textBackend = 'gpu';
       element.requestUpdate();
       chatWindow.requestUpdate();
       sidebar.requestUpdate();
       await element.updateComplete;
       await chatWindow.updateComplete;
       await sidebar.updateComplete;

       const composerDropdown = chatWindow.shadowRoot!.querySelector(
           '#composer-model-dropdown') as CustomDropdown;
       await composerDropdown.updateComplete;
       const options = Array.from(
           composerDropdown.querySelectorAll<HTMLElement>('.dropdown-item'));
       expect(options[0]!.getAttribute('role')).toBe('option');
       expect(options[0]!.getAttribute('aria-selected')).toBe('true');
       expect(options[1]!.getAttribute('aria-selected')).toBe('false');
     });

  it('exposes a first-focusable Skip to composer button and / shortcut without hijacking editable inputs',
     async () => {
       const skipBtn = element.shadowRoot!.querySelector(
                           '#skip-to-composer') as HTMLButtonElement;
       expect(skipBtn).toBeTruthy();
       expect(skipBtn.textContent!.trim()).toBe('Skip to composer');

       const chatWindow =
           element.shadowRoot!.querySelector('litert-chat-window')!;
       await chatWindow.updateComplete;
       const chatInput =
           chatWindow.shadowRoot!.querySelector('#chat-input') as HTMLElement;

       // Clicking / activating Skip to composer focuses #chat-input
       skipBtn.click();
       expect(chatWindow.shadowRoot!.activeElement).toBe(chatInput);

       // Pressing '/' when focus is on a non-editable button focuses #chat-input
       const themeBtn = element.shadowRoot!.querySelector(
                            '#btn-toggle-theme') as HTMLButtonElement;
       themeBtn.focus();
       expect(element.shadowRoot!.activeElement).toBe(themeBtn);
       const slashEvent = new KeyboardEvent(
           'keydown', {key: '/', bubbles: true, cancelable: true});
       window.dispatchEvent(slashEvent);
       expect(slashEvent.defaultPrevented).toBeTrue();
       expect(chatWindow.shadowRoot!.activeElement).toBe(chatInput);

       // Pressing '/' while focused inside an editable input is not intercepted
       const input = document.createElement('input');
       document.body.appendChild(input);
       input.focus();
       const typedSlash = new KeyboardEvent(
           'keydown', {key: '/', bubbles: true, cancelable: true});
       input.dispatchEvent(typedSlash);
       expect(typedSlash.defaultPrevented).toBeFalse();
       input.remove();
     });

  it('uses official Teal symbol on dark surfaces and official Blue symbol on light surfaces',
     async () => {
       const chatWindow =
           element.shadowRoot!.querySelector('litert-chat-window')!;
       element.theme = 'dark';
       element.requestUpdate();
       await element.updateComplete;
       await chatWindow.updateComplete;

       const headerLogo =
           element.shadowRoot!.querySelector('.brand-logo') as HTMLImageElement;
       const heroLogo = chatWindow.shadowRoot!.querySelector(
           '.hero-mark img') as HTMLImageElement;
       expect(headerLogo.getAttribute('src'))
           .toBe('./assets/LiteRT_Logo_Symbol-only_RGB_Color_Teal.svg');
       expect(heroLogo.getAttribute('src'))
           .toBe('./assets/LiteRT_Logo_Symbol-only_RGB_Color_Teal.svg');

       element.theme = 'light';
       element.requestUpdate();
       await element.updateComplete;
       await chatWindow.updateComplete;

       expect(headerLogo.getAttribute('src'))
           .toBe('./assets/LiteRT_Logo_Symbol-only_RGB_Color_Blue.svg');
       expect(heroLogo.getAttribute('src'))
           .toBe('./assets/LiteRT_Logo_Symbol-only_RGB_Color_Blue.svg');
     });

  it('synchronizes all meta[name="theme-color"] tags live with header surface colors across light and dark themes',
     async () => {
       document.querySelectorAll('meta[name="theme-color"]')
           .forEach(el => el.remove());
       const darkMeta = document.createElement('meta');
       darkMeta.setAttribute('name', 'theme-color');
       darkMeta.setAttribute('media', '(prefers-color-scheme: dark)');
       darkMeta.setAttribute('content', '#131720');
       const lightMeta = document.createElement('meta');
       lightMeta.setAttribute('name', 'theme-color');
       lightMeta.setAttribute('media', '(prefers-color-scheme: light)');
       lightMeta.setAttribute('content', '#f8fafc');
       document.head.append(darkMeta, lightMeta);

       window.localStorage.setItem('litertlm-theme-mode', 'light');
       element.remove();
       element = document.createElement('litert-lm-chat-app');
       ((element as unknown) as TestableChatApp).state = mockState;
       document.body.appendChild(element);
       await element.updateComplete;

       expect(darkMeta.getAttribute('content')).toBe('#f8fafc');
       expect(lightMeta.getAttribute('content')).toBe('#f8fafc');

       const themeBtn = element.shadowRoot!.querySelector(
                            '#btn-toggle-theme') as HTMLButtonElement;
       // Light -> System (which resolves to light on a light OS) -> Dark.
       for (let i = 0; i < 2 && element.theme === 'light'; i++) {
         themeBtn.click();
         await element.updateComplete;
       }
       expect(element.theme).toBe('dark');
       expect(darkMeta.getAttribute('content')).toBe('#131720');
       expect(lightMeta.getAttribute('content')).toBe('#131720');
       window.localStorage.removeItem('litertlm-theme-mode');
     });

  it('tracks Window Controls Overlay geometry and standalone display mode while preserving accessible h1',
     async () => {
       const navWithWco = navigator as Navigator & {
         windowControlsOverlay?: EventTarget & {
           visible: boolean;
           getTitlebarAreaRect: () => DOMRect;
         };
       };
       const originalDesc =
           Object.getOwnPropertyDescriptor(navigator, 'windowControlsOverlay');
       const wcoTarget = new EventTarget() as EventTarget & {
         visible: boolean;
         getTitlebarAreaRect: () => DOMRect;
       };
       let currentRect = new DOMRect(72, 0, window.innerWidth - 168, 44);
       wcoTarget.visible = true;
       wcoTarget.getTitlebarAreaRect = () => currentRect;

       Object.defineProperty(navigator, 'windowControlsOverlay', {
         configurable: true,
         value: wcoTarget,
       });

       try {
         element.remove();
         element = document.createElement('litert-lm-chat-app');
         ((element as unknown) as TestableChatApp).state = mockState;
         document.body.appendChild(element);
         await element.updateComplete;

         expect(element.displayMode).toBe('window-controls-overlay');
         expect(element.getAttribute('data-display-mode'))
             .toBe('window-controls-overlay');
         expect(element.style.getPropertyValue('--wco-left')).toBe('72px');
         expect(element.style.getPropertyValue('--wco-right')).toBe('96px');
         expect(element.style.getPropertyValue('--wco-height')).toBe('44px');

         currentRect = new DOMRect(0, 0, window.innerWidth - 138, 46);
         wcoTarget.dispatchEvent(new Event('geometrychange'));
         await element.updateComplete;
         expect(element.style.getPropertyValue('--wco-left')).toBe('0px');
         expect(element.style.getPropertyValue('--wco-right')).toBe('138px');
         expect(element.style.getPropertyValue('--wco-height')).toBe('46px');

         // In WCO mode, uncovered #btn-toggle-learn-more stays interactive to
         // close the open drawer while unrelated header buttons become inert.
         const header = element.shadowRoot!.querySelector('header')!;
         const learnMoreBtn = element.shadowRoot!.querySelector(
                                  '#btn-toggle-learn-more') as HTMLButtonElement;
         const codeBtn = element.shadowRoot!.querySelector(
                             '#btn-get-code') as HTMLButtonElement;
         const themeBtn = element.shadowRoot!.querySelector(
                              '#btn-toggle-theme') as HTMLButtonElement;
         learnMoreBtn.click();
         await element.updateComplete;
         expect(element.isLearnMoreOpen).toBeTrue();
         expect(header.hasAttribute('inert')).toBeFalse();
         expect(learnMoreBtn.hasAttribute('inert')).toBeFalse();
         expect(codeBtn.hasAttribute('inert')).toBeTrue();
         expect(themeBtn.hasAttribute('inert')).toBeTrue();
         learnMoreBtn.click();
         await element.updateComplete;
         expect(element.isLearnMoreOpen).toBeFalse();

         // In WCO mode, #btn-get-code stays interactive to toggle the code
         // dialog closed while the backdrop offsets below the titlebar.
         codeBtn.click();
         await element.updateComplete;
         expect(element.isCodeDialogOpen).toBeTrue();
         const codeBackdrop = element.shadowRoot!.querySelector(
                                  '#code-dialog-backdrop') as HTMLElement;
         expect(codeBackdrop.getBoundingClientRect().top).toBe(46);
         expect(header.hasAttribute('inert')).toBeFalse();
         expect(codeBtn.hasAttribute('inert')).toBeFalse();
         expect(learnMoreBtn.hasAttribute('inert')).toBeTrue();
         expect(themeBtn.hasAttribute('inert')).toBeTrue();
         codeBtn.click();
         await element.updateComplete;
         expect(element.isCodeDialogOpen).toBeFalse();

         // In WCO mode, confirmation backdrop offsets below the titlebar height.
         const confirmPromise = mockState.confirmHandler!({
           title: 'Test WCO Modal',
           message: 'Keep titlebar draggable.',
         });
         await element.updateComplete;
         const backdrop = element.shadowRoot!.querySelector(
                              '.confirm-backdrop') as HTMLElement;
         expect(backdrop.getBoundingClientRect().top).toBe(46);
         expect(header.hasAttribute('inert')).toBeFalse();
         expect(learnMoreBtn.hasAttribute('inert')).toBeTrue();
         (element.shadowRoot!.querySelector(
              '#btn-confirm-cancel') as HTMLButtonElement)
             .click();
         await confirmPromise;
         await element.updateComplete;

         wcoTarget.visible = false;
         element.setAttribute('data-display-mode', 'standalone');
         await element.updateComplete;
         expect(header.getBoundingClientRect().height).toBe(40);
         const h1 = header.querySelector('h1')!;
         expect(h1.textContent!.trim()).toBe('LiteRT-LM Web Chat');
         if (window.innerWidth > 560) {
           expect(h1.getBoundingClientRect().width).toBeGreaterThan(20);
         }
       } finally {
         if (originalDesc) {
           Object.defineProperty(
               navigator, 'windowControlsOverlay', originalDesc);
         } else {
           delete navWithWco.windowControlsOverlay;
         }
         document.documentElement.removeAttribute('data-display-mode');
       }
     });

  it('surfaces non-disruptive Service Worker update and offline pills cleanly',
     async () => {
       const reloadSpy = spyOn(
           element as unknown as {reloadPageForUpdate: () => void},
           'reloadPageForUpdate');
       const waitingWorker = {
         postMessage: jasmine.createSpy('waitingPostMessage'),
       } as unknown as ServiceWorker;
       const activeWorker = {
         postMessage: jasmine.createSpy('activePostMessage'),
       } as unknown as ServiceWorker;
       const fakeReg = Object.assign(new EventTarget(), {
         waiting: waitingWorker,
         installing: null,
         active: activeWorker,
         scope: './',
       }) as unknown as ServiceWorkerRegistration;

       const fakeSwContainer = Object.assign(
           new EventTarget(), {controller: {} as ServiceWorker});
       mockChatSession.isGenerating = true;
       element.observeServiceWorkerRegistration(fakeReg, fakeSwContainer);
       element.requestUpdate();
       await element.updateComplete;

       const updateBtn = element.shadowRoot!.querySelector(
                             '#btn-sw-update') as HTMLButtonElement;
       expect(updateBtn).toBeTruthy();
       expect(updateBtn.disabled).toBeTrue();

       mockChatSession.isGenerating = false;
       element.requestUpdate();
       await element.updateComplete;
       expect(updateBtn.disabled).toBeFalse();

       updateBtn.click();
       await element.updateComplete;
       expect(waitingWorker.postMessage)
           .toHaveBeenCalledOnceWith({type: 'SKIP_WAITING'});
       expect(element.shadowRoot!.querySelector('#btn-sw-update')).toBeNull();

       fakeSwContainer.dispatchEvent(new Event('controllerchange'));
       expect(reloadSpy).toHaveBeenCalledTimes(1);

       const origOnLine = Object.getOwnPropertyDescriptor(
           Object.getPrototypeOf(navigator), 'onLine');
       Object.defineProperty(navigator, 'onLine', {
         configurable: true,
         get: () => false,
       });
       try {
         window.dispatchEvent(new Event('offline'));
         await element.updateComplete;
         const offlinePill =
             element.shadowRoot!.querySelector('#offline-status-pill');
         expect(offlinePill).toBeTruthy();
         expect(offlinePill!.textContent!.trim()).toBe('Offline');
       } finally {
         if (origOnLine) {
           Object.defineProperty(navigator, 'onLine', origOnLine);
         } else {
           delete (navigator as unknown as {onLine?: boolean}).onLine;
         }
         window.dispatchEvent(new Event('online'));
         await element.updateComplete;
         expect(element.shadowRoot!.querySelector('#offline-status-pill'))
             .toBeNull();
       }
     });

  it('opens Get code dialog from header with live @litert-lm/core snippet, npm/HTML tabs, Copy, Tab trap, and Escape focus restoration',
     async () => {
       window.localStorage.removeItem(CODE_VARIANT_STORAGE_KEY);
       mockSettings.selectedModelPath = MODELS[0]!.path;
       mockSettings.samplerType = 'top_k';
       mockSettings.topK = 40;
       mockSettings.temperature = 0.7;
       mockSettings.visionBackend = 'off';
       element.requestUpdate();
       await element.updateComplete;

       // Chat composer must no longer render #btn-get-code.
       const chatWindow =
           element.shadowRoot!.querySelector('litert-chat-window')!;
       await chatWindow.updateComplete;
       expect(chatWindow.shadowRoot!.querySelector('#btn-get-code')).toBeNull();

       const codeBtn = element.shadowRoot!.querySelector<HTMLButtonElement>(
           'header .header-actions #btn-get-code')!;
       expect(codeBtn).toBeTruthy();
       expect(codeBtn.textContent?.trim()).toBe('Get Code');
       expect(codeBtn.getAttribute('aria-label')).toBe('Get Code');
       expect(codeBtn.getAttribute('aria-expanded')).toBe('false');

       codeBtn.click();
       await element.updateComplete;
       const dialogHost = element.shadowRoot!.querySelector<LitertCodeDialog>(
           'litert-code-dialog')!;
       expect(dialogHost).toBeTruthy();
       await dialogHost.updateComplete;
       await new Promise(resolve => requestAnimationFrame(resolve));

       expect(element.isCodeDialogOpen).toBeTrue();
       expect(codeBtn.getAttribute('aria-expanded')).toBe('true');

       const dialog = dialogHost.shadowRoot!.querySelector<HTMLElement>(
           '#code-snippet-dialog')!;
       expect(dialog).toBeTruthy();
       expect(dialog.getAttribute('role')).toBe('dialog');
       expect(dialog.getAttribute('aria-modal')).toBe('true');
       expect(dialog.getAttribute('aria-describedby')).toBe('code-dialog-desc');
       expect(dialog.querySelector('#code-dialog-desc')?.textContent?.trim())
           .toBe('Generated from your current model and chat settings.');

       const preText =
           dialog.querySelector('.code-popover-pre')!.textContent ?? '';
       expect(preText).toContain(`model: '${MODELS[0]!.path}'`);
       expect(preText).toContain('max_top_k: 40');
       expect(preText).toContain('use_autosized_ringbuffers: true');
       expect(preText).toContain('type: SamplerType.TOP_K');
       expect(preText).toContain('audioBackend: Backend.GPU');
       expect(preText).not.toContain('visionBackend');
       expect(preText).toContain(
           '// Disables image cache allocation (defaults to 4)\n  maxNumImages: 0,');

       // Live settings updates reflect immediately while dialog is open.
       mockSettings.temperature = 0.25;
       dialogHost.requestUpdate();
       await dialogHost.updateComplete;
       expect(dialog.querySelector('.code-popover-pre')!.textContent)
           .toContain('temperature: 0.25');

       // Default npm tab + npm footer hint (no unreleased warning banner).
       const npmTab =
           dialog.querySelector<HTMLButtonElement>('#tab-code-npm')!;
       const htmlTab =
           dialog.querySelector<HTMLButtonElement>('#tab-code-html')!;
       expect(npmTab.getAttribute('aria-selected')).toBe('true');
       expect(htmlTab.getAttribute('aria-selected')).toBe('false');
       expect(dialog.querySelector('#code-popover-unreleased-note')).toBeNull();
       expect(dialog.querySelector('.code-popover-install')?.textContent)
           .toContain('npm i @litert-lm/core');

       // Focus starts on Copy code button and copies npm snippet.
       const copyBtn =
           dialog.querySelector<HTMLButtonElement>('#btn-copy-model-code')!;
       expect(dialogHost.shadowRoot!.activeElement).toBe(copyBtn);

       copyBtn.click();
       await new Promise(resolve => setTimeout(resolve, 0));
       await dialogHost.updateComplete;
       expect(copyBtn.textContent).toContain('Copied');
       expect(mockClipboardWriteText.calls.mostRecent().args[0])
           .toContain('import {');

       // Keyboard ArrowRight switches to HTML variant, updates footer & copy
       // payload, and persists selection in storage across re-opens.
       npmTab.focus();
       npmTab.dispatchEvent(new KeyboardEvent(
           'keydown', {key: 'ArrowRight', bubbles: true, cancelable: true}));
       await dialogHost.updateComplete;
       expect(htmlTab.getAttribute('aria-selected')).toBe('true');
       expect(npmTab.getAttribute('aria-selected')).toBe('false');
       expect(dialogHost.shadowRoot!.activeElement).toBe(htmlTab);
       const htmlPreText =
           dialog.querySelector('.code-popover-pre')!.textContent ?? '';
       expect(htmlPreText).toContain('<!DOCTYPE html>');
       expect(htmlPreText).toContain('<script type="importmap">');
       expect(dialog.querySelector('.code-popover-install')?.textContent)
           .toContain('Save as .html');

       copyBtn.click();
       await new Promise(resolve => setTimeout(resolve, 0));
       await dialogHost.updateComplete;
       expect(mockClipboardWriteText.calls.mostRecent().args[0])
           .toContain('<!DOCTYPE html>');

       // Tab wraps within the dialog across shadow boundaries.
       const docsLink = dialog.querySelector<HTMLAnchorElement>(
           '.code-popover-docs-link')!;
       docsLink.focus();
       docsLink.dispatchEvent(new KeyboardEvent(
           'keydown', {key: 'Tab', bubbles: true, composed: true}));
       expect(dialogHost.shadowRoot!.activeElement).toBe(copyBtn);

       // '/' shortcut is ignored while the code dialog is open.
       const slashEvent = new KeyboardEvent(
           'keydown', {key: '/', bubbles: true, cancelable: true});
       window.dispatchEvent(slashEvent);
       expect(slashEvent.defaultPrevented).toBeFalse();

       // Escape closes the dialog and restores focus to #btn-get-code.
       dialog.dispatchEvent(new KeyboardEvent(
           'keydown',
           {key: 'Escape', bubbles: true, composed: true, cancelable: true}));
       await element.updateComplete;
       expect(element.isCodeDialogOpen).toBeFalse();
       expect(element.shadowRoot!.querySelector('litert-code-dialog'))
           .toBeNull();
       expect(element.shadowRoot!.activeElement).toBe(codeBtn);

       // Re-opening remembers the HTML variant from storage.
       codeBtn.click();
       await element.updateComplete;
       const reopened = element.shadowRoot!.querySelector<LitertCodeDialog>(
           'litert-code-dialog')!;
       await reopened.updateComplete;
       expect(reopened.shadowRoot!.querySelector('#tab-code-html')
                  ?.getAttribute('aria-selected'))
           .toBe('true');

       // Clicking backdrop closes the dialog and restores focus.
       const backdrop = element.shadowRoot!.querySelector<HTMLElement>(
           '#code-dialog-backdrop')!;
       backdrop.click();
       await element.updateComplete;
       expect(element.isCodeDialogOpen).toBeFalse();
       expect(element.shadowRoot!.activeElement).toBe(codeBtn);

       window.localStorage.removeItem(CODE_VARIANT_STORAGE_KEY);
     });

  it('maintains mutual exclusion between Get code dialog and Learn More drawer',
     async () => {
       const codeBtn = element.shadowRoot!.querySelector<HTMLButtonElement>(
           '#btn-get-code')!;
       const learnMoreBtn =
           element.shadowRoot!.querySelector<HTMLButtonElement>(
               '#btn-toggle-learn-more')!;

       learnMoreBtn.click();
       await element.updateComplete;
       expect(element.isLearnMoreOpen).toBeTrue();
       expect(element.isCodeDialogOpen).toBeFalse();

       codeBtn.click();
       await element.updateComplete;
       expect(element.isCodeDialogOpen).toBeTrue();
       expect(element.isLearnMoreOpen).toBeFalse();

       learnMoreBtn.click();
       await element.updateComplete;
       expect(element.isLearnMoreOpen).toBeTrue();
       expect(element.isCodeDialogOpen).toBeFalse();
     });

  it('renders Get Code dialog tokens with WCAG AA >= 4.5:1 contrast in both light and dark themes across npm and HTML tabs',
     async () => {
       const prevTheme = document.documentElement.getAttribute('data-theme');
       const prevElementTheme = element.getAttribute('data-theme');
       try {
         window.localStorage.removeItem(CODE_VARIANT_STORAGE_KEY);
         // Seed dark mode on the host element to verify theme switching does
         // not depend on the test environment defaulting to light mode.
         element.setAttribute('data-theme', 'dark');
         const codeBtn = element.shadowRoot!.querySelector<HTMLButtonElement>(
             '#btn-get-code')!;
         codeBtn.click();
         await element.updateComplete;

         const dialogHost = element.shadowRoot!.querySelector<LitertCodeDialog>(
             'litert-code-dialog')!;
         expect(dialogHost).toBeTruthy();
         await dialogHost.updateComplete;

         const pre = dialogHost.shadowRoot!.querySelector<HTMLElement>(
             '.code-popover-pre')!;
         const npmTab = dialogHost.shadowRoot!.querySelector<HTMLButtonElement>(
             '#tab-code-npm')!;
         const htmlTab = dialogHost.shadowRoot!.querySelector<HTMLButtonElement>(
             '#tab-code-html')!;

         for (const [tabName, tabBtn] of [
                  ['npm', npmTab],
                  ['html', htmlTab],
              ] as const) {
           tabBtn.click();
           await dialogHost.updateComplete;

           document.documentElement.setAttribute('data-theme', 'light');
           element.setAttribute('data-theme', 'light');
           const lightBg = getComputedStyle(pre).backgroundColor;
           expect(lightBg).toBe('rgb(241, 245, 249)');
           const spans = Array.from(
               pre.querySelectorAll<HTMLElement>('.hljs, [class*="hljs-"]'));
           expect(spans.length).toBeGreaterThan(5);
           const lightSampleColor = getComputedStyle(spans[1]!).color;
           for (const span of spans) {
             expect(wcagContrastRatio(getComputedStyle(span).color, lightBg))
                 .withContext(`light ${tabName} ${span.className}`)
                 .toBeGreaterThanOrEqual(4.5);
           }

           document.documentElement.setAttribute('data-theme', 'dark');
           element.setAttribute('data-theme', 'dark');
           const darkBg = getComputedStyle(pre).backgroundColor;
           expect(darkBg).toBe('rgb(8, 11, 16)');
           expect(getComputedStyle(spans[1]!).color).not.toBe(lightSampleColor);
           for (const span of spans) {
             expect(wcagContrastRatio(getComputedStyle(span).color, darkBg))
                 .withContext(`dark ${tabName} ${span.className}`)
                 .toBeGreaterThanOrEqual(4.5);
           }
         }
       } finally {
         window.localStorage.removeItem(CODE_VARIANT_STORAGE_KEY);
         if (prevTheme === null) {
           document.documentElement.removeAttribute('data-theme');
         } else {
           document.documentElement.setAttribute('data-theme', prevTheme);
         }
         if (prevElementTheme === null) {
           element.removeAttribute('data-theme');
         } else {
           element.setAttribute('data-theme', prevElementTheme);
         }
       }
     });
});
