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

import {CustomModel, SettingsStore} from './settings_store.js';

declare global {
  interface Window {
    showDirectoryPicker?: () => Promise<FileSystemDirectoryHandle>;
  }

  interface FileSystemHandle {
    queryPermission(descriptor?: {mode?: 'read' | 'readwrite'}): Promise<PermissionState>;
    requestPermission(descriptor?: {mode?: 'read' | 'readwrite'}): Promise<PermissionState>;
  }

  interface FileSystemDirectoryHandle {
    values(): AsyncIterable<FileSystemHandle>;
  }
}

// IndexedDB helpers to store Directory Handle
function openDB(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open('litertlm-local-dir', 1);
    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains('handles')) {
        db.createObjectStore('handles');
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function storeDirectoryHandle(handle: FileSystemDirectoryHandle): Promise<void> {
  const db = await openDB();
  return new Promise<void>((resolve, reject) => {
    const transaction = db.transaction('handles', 'readwrite');
    const store = transaction.objectStore('handles');
    const request = store.put(handle, 'local-dir');
    request.onsuccess = () => resolve();
    request.onerror = () => reject(request.error);
  });
}

async function getDirectoryHandle(): Promise<FileSystemDirectoryHandle | null> {
  try {
    const db = await openDB();
    return new Promise((resolve, reject) => {
      const transaction = db.transaction('handles', 'readonly');
      const store = transaction.objectStore('handles');
      const request = store.get('local-dir');
      request.onsuccess = () => resolve(request.result || null);
      request.onerror = () => reject(request.error);
    });
  } catch (e) {
    console.warn('[LiteRT-LM] IndexedDB not available or failed:', e);
    return null;
  }
}

async function* traverseDirectory(
    dirHandle: FileSystemDirectoryHandle,
    path = ''
): AsyncIterable<{ name: string; path: string; handle: FileSystemFileHandle }> {
  for await (const entry of dirHandle.values()) {
    const relativePath = path ? `${path}/${entry.name}` : entry.name;
    if (entry.kind === 'file') {
      if (entry.name.endsWith('.litertlm')) {
        yield {
          name: entry.name,
          path: relativePath,
          handle: entry as FileSystemFileHandle
        };
      }
    } else if (entry.kind === 'directory') {
      yield* traverseDirectory(entry as FileSystemDirectoryHandle, relativePath);
    }
  }
}

/** Persistence seam for storing and loading the mounted directory handle. */
export interface DirectoryHandleStorage {
  load: () => Promise<FileSystemDirectoryHandle | null>;
  store: (handle: FileSystemDirectoryHandle) => Promise<void>;
}

const DEFAULT_HANDLE_STORAGE: DirectoryHandleStorage = {
  load: getDirectoryHandle,
  store: storeDirectoryHandle,
};

/**
 * Service to manage local directory access via File System Access API.
 */
export class LocalDirectoryService {
  private dirHandle: FileSystemDirectoryHandle | null = null;
  private mountGeneration = 0;
  private scanGeneration = 0;
  private readonly handleRestoredPromise: Promise<void>;
  isAuthorized = false;

  get directoryName(): string | null {
    return this.dirHandle?.name ?? null;
  }

  get isSupported(): boolean {
    return 'showDirectoryPicker' in window;
  }

  constructor(
      private readonly settings: SettingsStore,
      private readonly updateCallback: () => void,
      private readonly updateStatus: (msg: string) => void,
      private readonly handleStorage: DirectoryHandleStorage =
          DEFAULT_HANDLE_STORAGE,
  ) {
    let resolveHandleRestored!: () => void;
    this.handleRestoredPromise = new Promise<void>((resolve) => {
      resolveHandleRestored = resolve;
    });
    void this.tryLoadExistingHandle(resolveHandleRestored);
  }

  private async tryLoadExistingHandle(resolveHandleRestored: () => void) {
    const generation = this.mountGeneration;
    let shouldScan = false;
    let shouldNotify = false;
    try {
      const handle = await this.handleStorage.load();
      if (!handle || generation !== this.mountGeneration) {
        return;
      }
      const permission = await handle.queryPermission({mode: 'read'});
      if (generation !== this.mountGeneration) {
        return;
      }
      this.dirHandle = handle;
      this.isAuthorized = permission === 'granted';
      shouldScan = this.isAuthorized;
      shouldNotify = true;
    } catch (e) {
      console.error('[LiteRT-LM] Failed to load existing directory handle:', e);
    } finally {
      resolveHandleRestored();
    }

    if (shouldScan) {
      await this.scanDirectory();
      if (generation !== this.mountGeneration) {
        return;
      }
    }
    if (shouldNotify) {
      this.updateCallback();
    }
  }

  async mountDirectory() {
    try {
      if (this.dirHandle && this.isAuthorized) {
        const change = confirm('Do you want to select a different local directory? (Cancel will just rescan the current one)');
        if (!change) {
          await this.scanDirectory();
          return;
        }
      }

      if (!window.showDirectoryPicker) {
        throw new Error('File System Access API is not supported in this browser.');
      }

      // Call as a method on window to preserve the required Window receiver.
      const handle = await window.showDirectoryPicker();
      const generation = ++this.mountGeneration;
      this.dirHandle = handle;
      this.isAuthorized = true;
      await this.handleStorage.store(handle);
      if (generation !== this.mountGeneration) {
        return;
      }
      await this.scanDirectory();
      if (generation !== this.mountGeneration) {
        return;
      }
      this.updateCallback();
    } catch (e) {
      if ((e as Error).name === 'AbortError') {
        this.updateStatus('Directory selection cancelled.');
      } else {
        console.error('[LiteRT-LM] Failed to mount directory:', e);
        this.updateStatus(`Failed to mount directory: ${(e as Error).message}`);
      }
    }
  }

  async scanDirectory() {
    if (!this.dirHandle || !this.isAuthorized) return;

    const mountGen = this.mountGeneration;
    const scanGen = ++this.scanGeneration;
    const isStale = () =>
        mountGen !== this.mountGeneration || scanGen !== this.scanGeneration;

    this.updateStatus('Scanning local directory...');
    const models: CustomModel[] = [];
    try {
      for await (const entry of traverseDirectory(this.dirHandle)) {
        if (isStale()) return;
        const file = await entry.handle.getFile();
        if (isStale()) return;
        models.push({
          name: entry.name.replace(/\.litertlm$/, ''),
          filename: entry.name,
          path: `local-dir://${entry.path}`,
          size: `${(file.size / 1e9).toFixed(2)} GB`
        });
      }
      if (isStale()) return;
      this.settings.localDirModels = models;
      this.settings.saveSettings();
      this.updateStatus(`Scanned ${models.length} local models.`);
    } catch (e) {
      if (isStale()) return;
      console.error('[LiteRT-LM] Failed to scan directory:', e);
      this.updateStatus(`Failed to scan directory: ${(e as Error).message}`);
    }
  }

  async getFile(path: string): Promise<File> {
    if (!this.dirHandle) {
      await this.handleRestoredPromise;
    }
    if (!this.dirHandle) {
      throw new Error('No local directory mounted.');
    }
    if (!this.isAuthorized) {
      const permission = await this.dirHandle.requestPermission({mode: 'read'});
      this.isAuthorized = permission === 'granted';
      this.updateCallback();
      if (!this.isAuthorized) {
        throw new Error('Permission denied to access local directory.');
      }
    }

    const relativePath = path.replace(/^local-dir:\/\//, '');
    const parts = relativePath.split('/');
    let currentDir = this.dirHandle;

    for (let i = 0; i < parts.length - 1; i++) {
      currentDir = await currentDir.getDirectoryHandle(parts[i]!);
    }

    const fileHandle = await currentDir.getFileHandle(parts[parts.length - 1]!);
    return await fileHandle.getFile();
  }
}
