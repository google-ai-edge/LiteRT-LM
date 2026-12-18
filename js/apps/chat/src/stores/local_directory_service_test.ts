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

import {DirectoryHandleStorage, LocalDirectoryService} from './local_directory_service.js';
import {SettingsStore} from './settings_store.js';

interface FakeDirHandle extends FileSystemDirectoryHandle {
  queryPermission: jasmine.Spy<
      (descriptor?: {mode?: 'read' | 'readwrite'}) => Promise<PermissionState>>;
  requestPermission: jasmine.Spy<
      (descriptor?: {mode?: 'read' | 'readwrite'}) => Promise<PermissionState>>;
}

function createFakeDirHandle(
    name: string,
    permission: PermissionState = 'granted',
    files: Record<string, File> = {},
    ): FakeDirHandle {
  const handle = {
    kind: 'directory' as const,
    name,
    queryPermission: jasmine.createSpy('queryPermission').and.resolveTo(permission),
    requestPermission: jasmine.createSpy('requestPermission').and.resolveTo(permission),
    values: async function* () {
      for (const [fileName, file] of Object.entries(files)) {
        yield {
          kind: 'file' as const,
          name: fileName,
          getFile: async () => file,
        } as unknown as FileSystemFileHandle;
      }
    },
    getFileHandle: async (fileName: string) => {
      const file = files[fileName];
      if (!file) {
        throw new Error(`File not found: ${fileName}`);
      }
      return {
        kind: 'file' as const,
        name: fileName,
        getFile: async () => file,
      } as unknown as FileSystemFileHandle;
    },
    getDirectoryHandle: async (dirName: string) => {
      throw new Error(`Directory not found: ${dirName}`);
    },
  };
  return handle as unknown as FakeDirHandle;
}

function flushMicrotasks(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

describe('LocalDirectoryService', () => {
  let settings: SettingsStore;
  let updateCallback: jasmine.Spy;
  let statuses: string[];
  let originalPickerDescriptor: PropertyDescriptor | undefined;

  beforeEach(() => {
    window.localStorage.clear();
    settings = new SettingsStore(() => {});
    updateCallback = jasmine.createSpy('updateCallback');
    statuses = [];
    originalPickerDescriptor =
        Object.getOwnPropertyDescriptor(window, 'showDirectoryPicker');
  });

  afterEach(() => {
    if (originalPickerDescriptor) {
      Object.defineProperty(window, 'showDirectoryPicker', originalPickerDescriptor);
    } else {
      delete (window as {showDirectoryPicker?: unknown}).showDirectoryPicker;
    }
    window.localStorage.clear();
  });

  function setShowDirectoryPicker(
      fn: () => Promise<FileSystemDirectoryHandle>) {
    Object.defineProperty(window, 'showDirectoryPicker', {
      configurable: true,
      writable: true,
      value: fn,
    });
  }

  for (const state of ['prompt', 'denied'] as const) {
    it(`opens directory picker with window receiver when restored handle is ${state}`,
       async () => {
         const oldHandle = createFakeDirHandle('old-models', state);
         const newFile = new File(['abc'], 'new.litertlm');
         const newHandle =
             createFakeDirHandle('new-models', 'granted', {'new.litertlm': newFile});
         const storage: DirectoryHandleStorage = {
           load: jasmine.createSpy('load').and.resolveTo(oldHandle),
           store: jasmine.createSpy('store').and.resolveTo(),
         };

         let capturedThis: unknown;
         setShowDirectoryPicker(async function(this: unknown) {
           capturedThis = this;
           return newHandle;
         });

         const service = new LocalDirectoryService(
             settings, updateCallback, (msg) => statuses.push(msg), storage);
         await flushMicrotasks();

         expect(service.directoryName).toBe('old-models');
         expect(service.isAuthorized).toBeFalse();

         await service.mountDirectory();

         expect(capturedThis).toBe(window);
         expect(oldHandle.requestPermission).not.toHaveBeenCalled();
         expect(storage.store).toHaveBeenCalledWith(newHandle);
         expect(service.directoryName).toBe('new-models');
         expect(service.isAuthorized).toBeTrue();
         expect(settings.localDirModels.map((m) => m.filename))
             .toEqual(['new.litertlm']);
       });
  }

  it('keeps existing unauthorized handle when directory picker is cancelled',
     async () => {
       const oldHandle = createFakeDirHandle('old-models', 'prompt');
       const storage: DirectoryHandleStorage = {
         load: jasmine.createSpy('load').and.resolveTo(oldHandle),
         store: jasmine.createSpy('store').and.resolveTo(),
       };
       const abortError = new DOMException('Cancelled', 'AbortError');
       setShowDirectoryPicker(async () => {
         throw abortError;
       });

       const service = new LocalDirectoryService(
           settings, updateCallback, (msg) => statuses.push(msg), storage);
       await flushMicrotasks();

       await service.mountDirectory();

       expect(service.directoryName).toBe('old-models');
       expect(service.isAuthorized).toBeFalse();
       expect(storage.store).not.toHaveBeenCalled();
       expect(statuses).toContain('Directory selection cancelled.');
     });

  it('confirms before replacing an already-authorized directory', async () => {
    const existingFile = new File(['x'], 'existing.litertlm');
    const existingHandle = createFakeDirHandle(
        'existing', 'granted', {'existing.litertlm': existingFile});
    const nextHandle = createFakeDirHandle('next', 'granted');
    const storage: DirectoryHandleStorage = {
      load: jasmine.createSpy('load').and.resolveTo(existingHandle),
      store: jasmine.createSpy('store').and.resolveTo(),
    };
    const pickerSpy =
        jasmine.createSpy('showDirectoryPicker').and.resolveTo(nextHandle);
    setShowDirectoryPicker(pickerSpy);

    const service = new LocalDirectoryService(
        settings, updateCallback, (msg) => statuses.push(msg), storage);
    await flushMicrotasks();
    expect(service.isAuthorized).toBeTrue();

    const confirmSpy = spyOn(window, 'confirm').and.returnValue(false);
    await service.mountDirectory();
    expect(confirmSpy).toHaveBeenCalledTimes(1);
    expect(pickerSpy).not.toHaveBeenCalled();
    expect(service.directoryName).toBe('existing');

    confirmSpy.and.returnValue(true);
    await service.mountDirectory();
    expect(pickerSpy).toHaveBeenCalledTimes(1);
    expect(service.directoryName).toBe('next');
  });

  it('does not let a slow initial load overwrite a newly mounted directory',
     async () => {
       let resolveLoad!: (h: FileSystemDirectoryHandle | null) => void;
       const loadPromise = new Promise<FileSystemDirectoryHandle | null>(
           (resolve) => {
             resolveLoad = resolve;
           });
       const oldHandle = createFakeDirHandle('old-models', 'prompt');
       const newHandle = createFakeDirHandle('new-models', 'granted');
       const storage: DirectoryHandleStorage = {
         load: () => loadPromise,
         store: jasmine.createSpy('store').and.resolveTo(),
       };
       setShowDirectoryPicker(async () => newHandle);

       const service = new LocalDirectoryService(
           settings, updateCallback, (msg) => statuses.push(msg), storage);

       await service.mountDirectory();
       expect(service.directoryName).toBe('new-models');
       expect(service.isAuthorized).toBeTrue();

       resolveLoad(oldHandle);
       await flushMicrotasks();

       expect(service.directoryName).toBe('new-models');
       expect(service.isAuthorized).toBeTrue();
     });

  it('waits for initial load in getFile and requests permission when needed',
     async () => {
       let resolveLoad!: (h: FileSystemDirectoryHandle | null) => void;
       const loadPromise = new Promise<FileSystemDirectoryHandle | null>(
           (resolve) => {
             resolveLoad = resolve;
           });
       const modelFile = new File(['data'], 'model.litertlm');
       const oldHandle = createFakeDirHandle(
           'old-models', 'prompt', {'model.litertlm': modelFile});
       oldHandle.requestPermission.and.resolveTo('granted');
       const storage: DirectoryHandleStorage = {
         load: () => loadPromise,
         store: jasmine.createSpy('store').and.resolveTo(),
       };

       const service = new LocalDirectoryService(
           settings, updateCallback, (msg) => statuses.push(msg), storage);

       const filePromise = service.getFile('local-dir://model.litertlm');
       resolveLoad(oldHandle);

       const file = await filePromise;
       expect(file).toBe(modelFile);
       expect(oldHandle.requestPermission)
           .toHaveBeenCalledWith({mode: 'read'});
       expect(service.isAuthorized).toBeTrue();
     });

  it('does not let a stale scan overwrite models or status after remount',
     async () => {
       let releaseSlowFile!: (file: File) => void;
       const slowFilePromise = new Promise<File>((resolve) => {
         releaseSlowFile = resolve;
       });
       const slowHandle = {
         kind: 'directory' as const,
         name: 'slow-dir',
         queryPermission: jasmine.createSpy('queryPermission')
                              .and.resolveTo('granted'),
         requestPermission: jasmine.createSpy('requestPermission')
                                .and.resolveTo('granted'),
         values: async function* () {
           yield {
             kind: 'file' as const,
             name: 'stale.litertlm',
             getFile: () => slowFilePromise,
           } as unknown as FileSystemFileHandle;
         },
       } as unknown as FileSystemDirectoryHandle;

       const freshFile = new File(['ok'], 'fresh.litertlm');
       const freshHandle = createFakeDirHandle(
           'fresh-dir', 'granted', {'fresh.litertlm': freshFile});
       const storage: DirectoryHandleStorage = {
         load: jasmine.createSpy('load').and.resolveTo(slowHandle),
         store: jasmine.createSpy('store').and.resolveTo(),
       };
       setShowDirectoryPicker(async () => freshHandle);
       spyOn(window, 'confirm').and.returnValue(true);
       const saveSpy = spyOn(settings, 'saveSettings').and.callThrough();

       const service = new LocalDirectoryService(
           settings, updateCallback, (msg) => statuses.push(msg), storage);
       await flushMicrotasks();

       await service.mountDirectory();
       expect(settings.localDirModels.map((m) => m.filename))
           .toEqual(['fresh.litertlm']);
       const savesAfterFresh = saveSpy.calls.count();
       const statusesAfterFresh = statuses.slice();

       releaseSlowFile(new File(['old'], 'stale.litertlm'));
       await flushMicrotasks();

       expect(settings.localDirModels.map((m) => m.filename))
           .toEqual(['fresh.litertlm']);
       expect(saveSpy.calls.count()).toBe(savesAfterFresh);
       expect(statuses).toEqual(statusesAfterFresh);
     });

  it('does not block getFile on the initial directory scan', async () => {
    let releaseScan!: () => void;
    const scanGate = new Promise<void>((resolve) => {
      releaseScan = resolve;
    });
    const modelFile = new File(['data'], 'model.litertlm');
    const dirHandle = {
      kind: 'directory' as const,
      name: 'models',
      queryPermission: jasmine.createSpy('queryPermission')
                           .and.resolveTo('granted'),
      requestPermission: jasmine.createSpy('requestPermission')
                             .and.resolveTo('granted'),
      values: async function* () {
        await scanGate;
      },
      getFileHandle: async (fileName: string) => {
        expect(fileName).toBe('model.litertlm');
        return {
          kind: 'file' as const,
          name: fileName,
          getFile: async () => modelFile,
        } as unknown as FileSystemFileHandle;
      },
    } as unknown as FileSystemDirectoryHandle;
    const storage: DirectoryHandleStorage = {
      load: jasmine.createSpy('load').and.resolveTo(dirHandle),
      store: jasmine.createSpy('store').and.resolveTo(),
    };

    const service = new LocalDirectoryService(
        settings, updateCallback, (msg) => statuses.push(msg), storage);

    const file = await service.getFile('local-dir://model.litertlm');
    expect(file).toBe(modelFile);

    releaseScan();
    await flushMicrotasks();
  });
});
